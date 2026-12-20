"""Static and time-dependent prediction models. Run from work/, using only new extracts.
Separate commands: python code/models.py fit ; python code/models.py explain.
No input from historical predictions. All per-patient quantities and weights stay private.
"""
import os
for env, n in (('OMP_NUM_THREADS','2'), ('OPENBLAS_NUM_THREADS','1'), ('MKL_NUM_THREADS','2')):
    os.environ[env] = n
from pathlib import Path
import argparse
import copy
import hashlib
import json
import platform
import time
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from scipy.stats import spearmanr
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

P = Path('private')
S = Path('summary')
F = Path('figs')
SEEDS = list(range(3101,3111))
STATIC = ['age','male','dm','hf','ht','ckd','cirrhosis','bmi']
LABELS = ['LR','Static','Dynamic','GRU']
COLORS=['#556575','#155B7C','#167765','#AD4E2C']
A,B,C,D=COLORS
plt.rcParams.update({'font.size':9, 'font.family':'DejaVu Sans', 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.edgecolor':'#AFB8BD','axes.titleweight':'bold',
    'axes.titlesize':10,'axes.labelsize':9,'axes.titlepad':10,'legend.frameon':False,
    'savefig.facecolor':'white','xtick.color':'#263746','ytick.color':'#263746'})
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def digest(f):
    with f.open('rb') as g:
        h=hashlib.sha256()
        for b in iter(lambda:g.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write(rows,stem):
    df=pd.DataFrame(rows)
    df.to_csv(S/('model_'+stem+'.csv'),index=False,encoding='utf-8-sig')
    return df

def savefig(fig,stem,private=False):
    fig.savefig((P if private else F)/(stem+'.png'),dpi=240,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)

def title(ax,t):
    ax.set_title(t,loc='left',color='#1C354A')

def safe_mean(x,how='median',axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        z={'median':np.nanmedian,'mean':np.nanmean,'std':np.nanstd,'min':np.nanmin,'max':np.nanmax}[how](x,axis=axis)
    return z

def metrics(y,p):
    valid=np.isfinite(y)&np.isfinite(p)
    y,p=y[valid],p[valid]
    ok=len(np.unique(y))==2
    return dict(n=len(y),events=int(np.sum(y)),
         auc=roc_auc_score(y,p) if ok else np.nan,
         ap=average_precision_score(y,p) if ok else np.nan,
         brier=brier_score_loss(y,p) if len(y) else np.nan,
         logloss=log_loss(y,p,labels=[0,1]) if len(y) else np.nan)

class Cohort:
    def __init__(self):
        self.d = d = pd.read_csv(P/'cohort.csv',low_memory=False)
        assert d.rid.is_unique and not d.rid.isna().any()
        assert set(d.split)=={'fit','tune','cal','conf','test'}
        assert d.y.isin([0,1]).all()
        self.y = d.y.to_numpy(float)
        self.s = d[STATIC].to_numpy(dtype=np.float32)
        self.idx = {g:np.flatnonzero(d.split.to_numpy()==g) for g in ['fit','tune','cal','conf','test']}
        self.fit, self.tune, self.test = [self.idx[g] for g in ['fit','tune','test']]
        assert np.unique(self.y[self.fit]).size==np.unique(self.y[self.tune]).size==2
        self.x,self.first,self.counts,self.names = self.load_seq('seq')
        self.n = len(d)
        self.labels = STATIC+self.names
        self.static = np.column_stack([self.s,self.first])
        self.dynamic,self.dnames = self.dyn(self.x,self.first,self.counts,self.names)

    def load_seq(self,stem):
        with np.load(P/(stem+'.npz'),allow_pickle=False) as v:
            x,first,c = [v[k].astype('f') for k in ['x','first','counts']]
            names=v['names'].astype(str).tolist()
            if 'rid' in v:
                assert np.array_equal(v['rid'].astype(str),self.d.rid.to_numpy().astype(str))
        assert len(names)==len(set(names)) and all(k.startswith(('v_','l_','m_')) for k in names)
        assert x.shape==c.shape==(len(self.d),6,len(names)) and first.shape==(len(self.d),len(names))
        assert np.isfinite(c).all() and (c>=0).all()
        return x,first,c,names

    def dyn(self,x,first,c,names):
        m=np.isfinite(x)
        h=np.arange(x.shape[1],dtype='f')[None,:,None]
        last=np.take_along_axis(x,(x.shape[1]-1-m[:,::-1].argmax(1))[:,None,:],axis=1)[:,0,:]
        N=m.sum(1)
        t=np.sum(m*h,axis=1)/np.maximum(N,1)
        dt=(h-t[:,None,:])*m
        den=(dt**2).sum(1)
        slope=np.where(N>=2,np.nansum(dt*x,1)/np.maximum(den,1e-4),np.nan)
        cols={'First':first,'Last':last,'Min':safe_mean(x,'min',1),'Max':safe_mean(x,'max',1),
              'Mean':safe_mean(x,'mean',1),'SD':safe_mean(x,'std',1),'Change':np.where(N>1,last-first,np.nan),
              'Slope':slope,'Count':c.sum(1),'Hours':N}
        return np.column_stack([self.s,*cols.values()]).astype('f'), STATIC+[k+'_'+x for k in cols for x in names]

def prep_tab(X,fit,how='median'):
    fill=np.nan_to_num(safe_mean(X[fit],how),nan=0)
    z=np.where(np.isfinite(X),X,fill)
    return z.astype('f'), fill

def train_tab(name,X,fit,tune,y,how='median',save=False):
    tic=time.perf_counter()
    z,fill=prep_tab(X,fit,how)
    ytr=y[fit].astype(int)
    yt=y[tune].astype(int)
    if min(np.unique(ytr).size,np.unique(yt).size)<2: raise ValueError('Need both classes')
    hist=[]
    if name=='LR':
        mu=z[fit].mean(0);sd=z[fit].std(0)
        sd=np.where(sd<1e-6,1,sd)
        z=((z-mu)/sd).astype(float)
        score=np.inf
        for penalty in [.1,1,10]:
            cand=LogisticRegression(C=penalty,max_iter=1500,tol=1e-7,solver='lbfgs')
            cand.fit(z[fit],ytr)
            a=cand.predict_proba(z[tune])[:,1]
            loss=log_loss(yt,a)
            hist.append(dict(model=name,iteration=penalty,tune_loss=loss,tune_auc=roc_auc_score(yt,a),
                      fit_loss=log_loss(ytr,cand.predict_proba(z[fit])[:,1])))
            if loss<score: score=loss;model=cand
        if save: np.savez(P/'model_LR.npz',fill=fill,mu=mu,sd=sd,coef=model.coef_,intercept=model.intercept_,C=model.C)
        choice=model.C
        size=model.coef_.size+1
    else:
        kw=dict(objective='binary',metric=['binary_logloss','auc'],learning_rate=.04,num_leaves=15,
                min_data_in_leaf=25,feature_fraction=1.0,lambda_l2=1.0,verbosity=-1,deterministic=True,
                force_col_wise=True,seed=3101,num_threads=2,max_bin=127)
        tr=lgb.Dataset(z[fit],label=ytr)
        val=lgb.Dataset(z[tune],label=yt,reference=tr)
        rec={}
        model=lgb.train(kw,tr,num_boost_round=300,valid_sets=[tr,val],valid_names=['fit','tune'],
            callbacks=[lgb.record_evaluation(rec),lgb.early_stopping(25,first_metric_only=True,verbose=False)])
        choice=model.best_iteration
        hist=[dict(model=name,iteration=i+1,fit_loss=u,tune_loss=v,tune_auc=w) for i,(u,v,w) in enumerate(
            zip(rec['fit']['binary_logloss'],rec['tune']['binary_logloss'],rec['tune']['auc']))]
        size=sum(t['num_leaves'] for t in model.dump_model()['tree_info'])
        if save:
            model.save_model(str(P/f'model_{name}.txt'))
            np.save(P/f'model_{name}_fill.npy',fill)
    took=time.perf_counter()-tic
    tic=time.perf_counter()
    p=model.predict_proba(z)[:,1] if name=='LR' else model.predict(z,num_threads=2)
    predtime=time.perf_counter()-tic
    return p,dict(model=name,selected=choice,fit_s=took,infer_ms_per1000=predtime*1e6/len(z),
                  size=size,unit='coefficients' if name=='LR' else 'leaf values'),hist,model,z

def inputs(x,c,s,fit,method='median',drop_mask=False,drop_freq=False,mask_only=False):
    """Observed values are hourly last values; no look-ahead interpolation.
    The value channel at an unobserved hour carries the fit-set central value.
    """
    ss,fill=prep_tab(s,fit,method)
    sm=ss[fit].mean(0);sd=ss[fit].std(0);sd=np.where(sd<1e-6,1,sd)
    static=(ss-sm)/sd
    a=x[fit].reshape(-1,x.shape[-1])
    center=np.nan_to_num(safe_mean(a,method))
    scale=np.nan_to_num(safe_mean(a,'std'),nan=1)
    scale=np.where(scale<1e-6,1,scale)
    obs=np.isfinite(x)
    vals=np.where(obs,(x-center)/scale,0).astype('f')
    if mask_only: vals.fill(0)
    elapsed=np.ones_like(x)
    for t in range(1,x.shape[1]):
        elapsed[:,t,:]=1+elapsed[:,t-1,:]*(~obs[:,t-1,:])
    freq=np.log1p(c)
    if drop_freq: freq.fill(0)
    mask=obs.astype('f')
    if drop_mask: mask.fill(0);elapsed.fill(0);freq.fill(0)
    arr=np.concatenate([vals,mask,elapsed/6,freq],axis=2)
    trans=dict(fill=fill,sm=sm,sd=sd,center=center,scale=scale)
    return torch.from_numpy(np.ascontiguousarray(arr,dtype='f')),torch.from_numpy(np.ascontiguousarray(static,dtype='f')),trans

class GRU(nn.Module):
    """GRU consumes hourly dynamic inputs; static branch enters after recurrence."""
    def __init__(self,m,q,decay=False):
        super().__init__()
        self.decay=decay;self.m=m
        if decay:
            self.xw=nn.Parameter(torch.ones(m))
            self.xb=nn.Parameter(torch.zeros(m))
            self.hw=nn.Linear(m,32)
            self.rnn=nn.GRUCell(4*m,32)
        else:
            self.rnn=nn.GRU(4*m,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+q,16),nn.ReLU(),nn.Dropout(.15),nn.Linear(16,1))
    def forward(self,a,s):
        if self.decay:
            last=a.new_zeros((a.shape[0],self.m))
            h=a.new_zeros((a.shape[0],32))
            for t in range(a.shape[1]):
                val,mask,delta,count=a[:,t,:].chunk(4,dim=1)
                dx=torch.exp(-torch.relu(self.xw*delta+self.xb))
                dh=torch.exp(-torch.relu(self.hw(delta)))
                last=mask*val+(1-mask)*last
                v=mask*val+(1-mask)*dx*last
                h=self.rnn(torch.cat([v,mask,delta,count],dim=1),dh*h)
        else:
            h=self.rnn(a)[1][-1]
        return self.head(torch.cat([h,s],dim=1)).flatten()

def make_model(a,s,decay=False):
    return GRU(a.shape[-1]//4,s.shape[-1],decay)

@torch.no_grad()
def logits(net,a,s):
    net.eval()
    return torch.cat([net(a[k:k+512],s[k:k+512]) for k in range(0,len(a),512)]).numpy()

def train_gru(a,s,fit,tune,y,seed,decay=False,save=False):
    tic=time.perf_counter()
    torch.manual_seed(seed)
    net=make_model(a,s,decay)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    lab=torch.tensor(y,dtype=torch.float32)
    best=np.inf;rows=[];choice=0
    va=a[tune];vs=s[tune]
    for epoch in range(1,41):
        net.train();total=0.
        for batch in torch.tensor(fit)[torch.randperm(len(fit))].split(256):
            opt.zero_grad(set_to_none=True)
            b=net(a[batch],s[batch])
            loss=nn.functional.binary_cross_entropy_with_logits(b,lab[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5)
            opt.step()
            total+=float(loss.detach())*len(batch)
        v=logits(net,va,vs).astype(float)
        vl=float(np.mean(np.logaddexp(0.,v)-y[tune]*v))
        rows.append(dict(model='GRU',seed=seed,iteration=epoch,fit_loss=total/len(fit),tune_loss=vl,
                         tune_auc=roc_auc_score(y[tune],v)))
        if vl<best-1e-6:
            best=vl;weights=copy.deepcopy(net.state_dict());choice=epoch
        if epoch-choice>=6:break
    net.load_state_dict(weights);net.eval()
    took=time.perf_counter()-tic
    tic=time.perf_counter();p=expit(logits(net,a,s).astype(float))
    speed=time.perf_counter()-tic
    if save:np.savez(P/f'model_GRU_{seed}.npz',**{k:v.numpy() for k,v in weights.items()})
    return p,dict(model='GRU-D' if decay else 'GRU',seed=seed,selected=choice,fit_s=took,
                  infer_ms_per1000=speed*1e6/len(p),size=sum(x.numel() for x in net.parameters()),
                  unit='trainable parameters'),rows,net

def load_net(a,s,seed):
    net=make_model(a,s)
    with np.load(P/f'model_GRU_{seed}.npz') as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f})
    net.eval();return net

def fit_main(z):
    print('Models | fit / internal tuning. External metrics locked.',flush=True)
    history=[];details=[];pred=z.d[['rid','split','y']].copy()
    run={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
         'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
         'sklearn':sklearn.__version__,'lightgbm':lgb.__version__,
         'static':z.labels,'dynamic':z.dnames,'features':z.names,'seeds':SEEDS,
         'input_checksums':{f:digest(P/f) for f in ('cohort.csv','seq.npz')}}
    (P/'model_contract.json').write_text(json.dumps(run,indent=2),encoding='utf8')
    for name in LABELS[:3]:
        pred[name],detail,h,_,_=train_tab(name,z.dynamic if name=='Dynamic' else z.static,z.fit,z.tune,z.y,save=True)
        details.append(detail);history.extend(h)
        print('Model fitted',name,flush=True)
    a,s,tr=inputs(z.x,z.counts,z.s,z.fit)
    np.savez(P/'model_GRU_preprocess.npz',**tr)
    raw=[]
    for seed in SEEDS:
        p,detail,h,_=train_gru(a,s,z.fit,z.tune,z.y,seed,save=True)
        raw.append(p);details.append(detail);history.extend(h)
        print('Model fitted GRU',seed,flush=True)
    pred['GRU']=np.mean(raw,axis=0)
    pp=pred[LABELS].to_numpy()
    assert np.isfinite(pp).all() and ((pp>0)&(pp<1)).all()
    np.save(P/'model_raw_seeds.npy',np.asarray(raw))
    write(history,'learning'); write(details,'complexity')
    write([dict(model=m,split=i,**metrics(z.y[k],pred[m].to_numpy()[k])) for m in LABELS for i,k in z.idx.items() if i in ('fit','tune')],'development')
    pred.to_csv(P/'pred.csv',index=False)
    print('Models | predictions ready for checks',flush=True)

def setup_explanation(z):
    """Read frozen inputs and replay all fitted predictors. No fit of main models."""
    run=json.loads((P/'model_contract.json').read_text(encoding='utf8'))
    assert all(digest(P/f)==h for f,h in run['input_checksums'].items())
    pred=pd.read_csv(P/'pred.csv')
    assert np.array_equal(pred.rid.to_numpy(),z.d.rid.to_numpy())
    assert np.array_equal(pred.split.to_numpy(),z.d.split.to_numpy())
    assert np.array_equal(pred.y.to_numpy(),z.y)
    with np.load(P/'model_LR.npz') as f:
        X=(np.where(np.isfinite(z.static),z.static,f['fill'])-f['mu'])/f['sd']
        lr=expit((X.astype(float)@f['coef'].T+f['intercept']).ravel())
    replay=dict(LR=float(np.max(np.abs(lr-pred.LR))))
    for name in ('Dynamic','Static'):
        model=lgb.Booster(model_file=str(P/f'model_{name}.txt'))
        src=z.static if name=='Static' else z.dynamic
        X=np.where(np.isfinite(src),src,np.load(P/f'model_{name}_fill.npy'))
        replay[name]=float(np.max(np.abs(model.predict(X,num_threads=2)-pred[name])))
    a,s,pre=inputs(z.x,z.counts,z.s,z.fit)
    with np.load(P/'model_GRU_preprocess.npz') as f:
        assert all(np.allclose(f[k],v) for k,v in pre.items())
    nets=[load_net(a,s,se) for se in SEEDS]
    raw=np.load(P/'model_raw_seeds.npy')
    p=np.array([expit(logits(net,a,s).astype(float)) for net in nets])
    replay['GRU']=float(np.max(np.abs(p.mean(0)-pred.GRU)))
    replay['GRU_seeds']=float(np.max(np.abs(p-raw)))
    assert max(replay.values())<1e-6, 'Prediction replay failed'
    write([dict(model=k,abs_max_error=v) for k,v in replay.items()],'replay')
    return pred,model,X,a,s,nets,raw

def variant_studies(z,pred,a,s,nets,raw):
    """Exploratory variants use one fixed seed matching a main run.
    This is not full refitting in clinical subgroups or a test-data tuning exercise."""
    rows=[];out={};traces=[];alt_contrib=[]
    fit,tune,test=z.fit,z.tune,z.test
    y=z.y; nm=np.array(z.names)
    def measure(study,name,p,idx=test,target=y):
        m=metrics(target[idx],p[idx])
        ref=raw[0] if name=='GRU' else pred[name].to_numpy()
        r=metrics(target[idx],ref[idx])
        rows.append(dict(study=study,model=name,**m,
                         delta_auc=m['auc']-r['auc'] if study!='S13_early' else np.nan,
                         delta_ap=m['ap']-r['ap'] if study!='S13_early' else np.nan,
                         delta_brier=m['brier']-r['brier'] if study!='S13_early' else np.nan))
        out[study+'__'+name]=p[idx]
    for name in LABELS: measure('ref',name,raw[0] if name=='GRU' else pred[name].to_numpy())
    def variant(study,keep=None,h=6,how='median',decay=False,relaxed=False,others=False,**kwargs):
        if keep is None:keep=np.ones(len(nm),bool)
        x,f,c,names=z.load_seq('relaxed') if relaxed else (z.x,z.first,z.counts,z.names)
        assert names==z.names
        x=x[:,:h,:][:,:,keep];c=c[:,:h,:][:,:,keep];f=f[:,keep]
        print('Variant',study,flush=True)
        if others:
            sta=np.column_stack([z.s,f]);dyn,_=z.dyn(x,f,c,nm[keep].tolist())
            if kwargs.get('drop_freq'):
                dyn=dyn[:,:-2*int(keep.sum())]
            for name in LABELS[:3]:
                if study.startswith('S14') and name!='Dynamic':continue
                est,desc,_,_,_=train_tab(name,dyn if name=='Dynamic' else sta,fit,tune,y,how)
                traces.append(dict(study=study,**desc))
                measure(study,name,est)
        inputs_a,inputs_s,_=inputs(x,c,z.s,fit,method=how,**kwargs)
        pp,desc,_,_=train_gru(inputs_a,inputs_s,fit,tune,y,SEEDS[0],decay=decay)
        traces.append(dict(study=study,**desc))
        measure(study,'GRU',pp)
    for lab,target in [('S01_first','y_first'),('S02_min','y_min')]:
        if target not in z.d:continue
        ty=z.d[target].to_numpy(dtype=float); use=np.isin(ty,[0,1])
        itr,itu,ite=[ids[use[ids]] for ids in [fit,tune,test]]
        if any(np.unique(ty[q]).size<2 for q in (itr,itu,ite)):continue
        p,desc,_,m,X=train_tab('Static',z.static,itr,itu,ty)
        traces.append(dict(study=lab,**desc,nfit=len(itr),ntune=len(itu)))
        measure(lab,'Static',p,ite,ty)
        attr=np.abs(m.predict(X[ite],pred_contrib=True,num_threads=2)[:,:-1]).mean(0)
        alt_contrib += [dict(analysis=lab,feature=k,mean_abs_logodds=v) for k,v in zip(z.labels,attr)]
    if alt_contrib:write(alt_contrib,'alternative_shap')
    for col,lab in [('m_abx','S06_no_antibiotics'),('m_pressor','S07_no_pressor')]:
        if col not in nm: raise ValueError('Expected treatment name: '+col)
        variant(lab,nm!=col,others=True)
    variant('S08_no_therapy',~np.char.startswith(nm,'m_'),others=True)
    variant('S10_mean_imputation',how='mean',others=True)
    variant('S14_no_explicit_frequency',drop_freq=True,others=True)
    if (P/'relaxed.npz').exists():
        variant('S15_charttime_relaxed',relaxed=True,others=True)
    # Secondary temporal study entirely inside development; no overlap of year intervals.
    years=z.d.era.str.extract(r'(\d{4})\D+(\d{4})').astype(float).values
    dev=z.d.split.isin(['fit','tune']).to_numpy()
    # Preferred start of secondary period 2017; if unavailable, last clearly separate period.
    valid=dev&np.isfinite(years).all(1)
    ends=sorted(set(years[valid,1]),reverse=True)
    candidates=[2017]+[int(i)+1 for i in ends if i<2016]
    for yr in candidates:
        early=np.flatnonzero(valid&(years[:,1]<yr))
        late=np.flatnonzero(valid&(years[:,0]>=yr))
        if len(early)<300 or len(late)<100: continue
        early=np.random.default_rng(1012).permutation(early)
        it,iv=early[:int(.8*len(early))],early[int(.8*len(early)):]
        if any(np.unique(y[q]).size<2 for q in [it,iv,late]):continue
        for name in LABELS:
            if name=='GRU':
                aa,ss,_=inputs(z.x,z.counts,z.s,it)
                pp,desc,_,_=train_gru(aa,ss,it,iv,y,SEEDS[0])
            else:
                pp,desc,_,_,_=train_tab(name,z.dynamic if name=='Dynamic' else z.static,it,iv,y)
            traces.append(dict(study='S13_early',**desc,year_boundary=yr,nfit=len(it),ntune=len(iv)))
            measure('S13_early',name,pp,late)
        break
    variant('G08_first_2h',h=2)
    variant('G08_first_4h',h=4)
    variant('G10_no_vitals',~np.char.startswith(nm,'v_'))
    variant('G11_no_labs',~np.char.startswith(nm,'l_'))
    variant('G13_no_indicators',drop_mask=True)
    variant('G14_mask_count_only_plus_static',mask_only=True)
    # Perturbation of existing validation inputs only. Carries hour-specific gaps with them.
    ords=np.random.default_rng(3101).random((len(test),6)).argsort(axis=1)
    shuffled=a[test][np.arange(len(test))[:,None],ords]
    p=np.full(len(z.d),np.nan)
    p[test]=expit(logits(nets[0],shuffled,s[test]).astype(float))
    measure('G15_shuffled_steps', 'GRU',p)
    variant('G20_GRUD_like',decay=True)
    np.savez(P/'model_sens_predictions.npz',**out)
    write(traces,'variant_fit')
    df=write(rows,'sensitivity')
    return df

def raw_tiers(z,p,kind):
    cal=z.idx['cal']
    y=z.y[cal]
    low=np.sort(p[cal][y==1])[::-1][max(0,int(np.ceil(.9*y.sum()-1e-10))-1)]
    high=np.quantile(p[cal],.8)
    tiers=np.where(p>=high,2,np.where(p>=low,1,0)) if low<high else np.where(p>=low,2,0)
    return tiers,dict(model=kind,low=low,high=high)

def rank_boot(vals,names,n=1000):
    """Bootstrap validation patients conditional on fixed models, not refit instability."""
    rng=np.random.default_rng(3860)
    vals=np.abs(vals);mean=vals.mean(0)
    means=np.stack([vals[rng.integers(len(vals),size=len(vals))].mean(0) for _ in range(n)])
    ranks=(-means).argsort(axis=1,kind='stable').argsort(axis=1)+1
    d=pd.DataFrame(dict(feature=names,mean_abs=mean,lo=np.quantile(means,.025,axis=0),
        hi=np.quantile(means,.975,axis=0),median_rank=np.median(ranks,axis=0),
        rank_lo=np.quantile(ranks,.025,axis=0),rank_hi=np.quantile(ranks,.975,axis=0),
        top5=(ranks<=5).mean(0)))
    return d.sort_values('mean_abs',ascending=False)

def grouped_stats(tiers,v,names,stem):
    rows=[]
    for k in np.unique(tiers):
        a=v[tiers==k]
        if len(a)<10: continue
        rows.extend([dict(raw_tier=k,n=len(a),feature=f,mean_abs=float(np.abs(c).mean()),mean_signed=float(c.mean()))
                     for f,c in zip(names,a.T)])
    write(rows,stem)

def rankplot(ax,rank,color,k=10):
    data=rank.iloc[:k].iloc[::-1];i=np.arange(len(data))
    ax.barh(i,data.mean_abs,color=color,alpha=.89,height=.70)
    ax.hlines(i,data.lo,data.hi,lw=1.5,color='#182931')
    ax.set_yticks(i,[x.replace('_',' ') for x in data.feature])
    ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    ax.set_xlabel('Mean absolute attribution (95% CI)')

def heat(fig,ax,data,labels,unit='Mean absolute attribution'):
    im=ax.imshow(data,aspect='auto',cmap='YlGnBu',vmin=0)
    ax.set_yticks(np.arange(len(labels)),[str(v).replace('_',' ') for v in labels])
    ax.set_xticks(range(data.shape[1]),range(1,data.shape[1]+1));ax.set_xlabel('Hour after ICU entry')
    cb=fig.colorbar(im,ax=ax,shrink=.80,pad=.03,aspect=25);cb.ax.set_ylabel(unit,fontsize=8)

def explain_tree(z,pred,model,X):
    ids=z.test;labels=np.array(z.labels);rawpred=pred.Static.to_numpy()
    v=model.predict(X[ids],pred_contrib=True,num_threads=2)
    assert np.allclose(expit(v.sum(1)),rawpred[ids],atol=1e-7)
    np.save(P/'model_static_contributions.npy',v)
    sh=v[:,:-1];origin=v[:,-1].mean()
    rank=rank_boot(sh,labels)
    write(rank,'shap_rank')
    idx=np.argsort(-np.abs(sh).mean(0))
    tier,bounds=raw_tiers(z,rawpred,'Static')
    grouped_stats(tier[ids],sh,labels,'shap_by_raw_tier')
    fig,axes=plt.subplots(2,2,figsize=(12.6,9.1),layout='constrained')
    ax=axes[0,0];title(ax,'A   Validation ranking  |  TreeSHAP'); rankplot(ax,rank,B)
    # Public distribution: binned count density, never raw individual dots.
    ax=axes[0,1];title(ax,'B   Contribution distributions')
    show=idx[:10][::-1]
    lim=max(.01,np.quantile(np.abs(sh[:,show]),.995))
    edges=np.linspace(-lim,lim,29)
    for i,j in enumerate(show):
        h,_=np.histogram(np.clip(sh[:,j],-lim,lim),edges)
        centers=(edges[1:]+edges[:-1])/2
        keep=h>=10
        ax.scatter(centers[keep],np.full(keep.sum(),i),c=np.where(centers[keep]>=0,D,B),
                   s=(h[keep]/max(h.max(),1))**.6*155,alpha=.72,lw=0)
    ax.axvline(0,color=A,alpha=.4,lw=.8)
    ax.set_yticks(range(10),[x.replace('_',' ') for x in labels[show]])
    ax.set_xlabel('Log-odds contribution · circle area reflects frequency')
    # Strongly supported groups only, no unaggregated coordinates in public plots.
    continuous=[j for j in idx if len(np.unique(X[ids,j]))>=8]
    dep_rows=[]
    for ax,j,panel in zip(axes[1],continuous[:2],['C','D']):
        title(ax,panel+'   '+labels[j].replace('_',' ')+'  |  grouped dependence')
        raw=z.static[ids,j]; subset=np.isfinite(raw)
        valid=raw[subset]; scores=sh[subset,j]
        if len(valid)<25: continue
        edges=np.unique(np.quantile(valid,np.linspace(0,1,11)))
        groups=np.digitize(valid,edges[1:-1])
        out=[]
        for g in np.unique(groups):
            xg=valid[groups==g];sg=scores[groups==g]
            if len(xg)<10:continue
            out.append(dict(feature=labels[j],x_mean=xg.mean(),n=len(xg),
                            shap_mean=sg.mean(),se=sg.std(ddof=1)/np.sqrt(len(xg))))
        dep_rows+=out
        if out:
            b=pd.DataFrame(out)
            ax.errorbar(b.x_mean,b.shap_mean,fmt='o-',yerr=1.96*b.se,color=B,capsize=3)
        ax.axhline(0,color=A,lw=.7);ax.set_xlabel('Observed value · bin mean');ax.set_ylabel('Mean contribution (log odds), 95% CI')
    write(dep_rows,'shap_dependence')
    savefig(fig,'Fig4')
    # Actual individual contributions restricted to local private/ only.
    ex=int(np.argsort(rawpred[ids])[len(ids)//2]);sel=idx[:10]
    fig,axes=plt.subplots(1,3,figsize=(16,5.7),layout='constrained')
    ax=axes[0];title(ax,'A   Local only · SHAP beeswarm')
    jitter=np.random.default_rng(333)
    for i,j in enumerate(sel[::-1]):
        x=sh[:,j]
        bins=np.linspace(x.min()-1e-6,x.max()+1e-6,32)
        q=np.digitize(x,bins);cnt=np.bincount(q)
        dy=jitter.uniform(-1,1,len(x))*np.sqrt(cnt[q]/cnt.max())*.34
        color=pd.Series(X[ids,j]).rank(pct=True).to_numpy()
        ax.scatter(x,dy+i,c=color,s=4,alpha=.5,cmap='coolwarm',vmin=0,vmax=1,lw=0)
    ax.set_yticks(np.arange(len(sel)),labels[sel][::-1]);ax.set_xlabel('SHAP · blue = low, red = high feature rank')
    ax=axes[1];title(ax,'B   Local only · median-risk example')
    ss=sh[ex,sel]
    ss=np.r_[sh[ex].sum()-ss.sum(),ss[::-1]]
    starts=origin+np.r_[0,np.cumsum(ss[:-1])]
    ax.barh(range(len(ss)),ss,left=starts,color=[D if x>0 else B for x in ss])
    ax.axvline(origin,color=A,ls='--');ax.axvline(origin+ss.sum(),color=A)
    ax.set_yticks(range(len(ss)),['Remaining features']+labels[sel][::-1].tolist())
    ax.set_xlabel('Raw score (dashed: base; solid: prediction)')
    ax=axes[2];title(ax,'C   Local only · decision paths')
    sub=np.argsort(rawpred[ids])[np.linspace(0,len(ids)-1,min(50,len(ids))).astype(int)]
    steps=np.column_stack([sh[sub].sum(1)-sh[sub][:,sel].sum(1),sh[sub][:,sel[::-1]]])
    for i,p in enumerate(sub):
        ax.plot(origin+np.r_[0,np.cumsum(steps[i])],np.arange(len(ss)+1),lw=.8,alpha=.65,color=plt.cm.coolwarm(rawpred[ids[p]]))
    ax.set_yticks(range(len(ss)+1),['Base','Others']+labels[sel][::-1].tolist())
    ax.set_xlabel('Cumulative raw score')
    savefig(fig,'model_individual_tree',True)
    # Model-specific second differences of partial dependence at prespecified quantiles.
    inter=[]
    for k,w in [('age','creat'),('pressor','lact'),('age','bmi'),('ckd','creat')]:
        one=next((i for i,t in enumerate(labels) if k in t.lower() or (k=='creat' and t.lower() in ('l_scr','l_cr'))),None)
        two=next((i for i,t in enumerate(labels) if w in t.lower() or (w=='creat' and t.lower() in ('l_scr','l_cr'))),None)
        if one is None or two is None:continue
        q,r=[np.unique(np.quantile(X[z.fit,i],[.1,.5,.9])) for i in [one,two]]
        if min(len(q),len(r))<2:continue
        vals=np.empty((len(q),len(r)))
        for h,mv in enumerate(q):
            for u,nv in enumerate(r):
                tmp=X[ids].copy();tmp[:,one]=mv;tmp[:,two]=nv
                vals[h,u]=model.predict(tmp,raw_score=True,num_threads=2).mean()
        for h in range(len(q)):
            for u in range(len(r)):
                inter.append(dict(a=labels[one],b=labels[two],x=q[h],z=r[u],mean_score=vals[h,u],
                                  second_difference=vals[h,u]-vals[h,0]-vals[0,u]+vals[0,0]))
    write(inter,'shap_feature_dependence_interaction')
    return rank,bounds

def integrated_gradients(net,a,s,steps=48):
    """Midpoint integration from an all-zero, scaled input reference, probability scale."""
    net.eval(); net.requires_grad_(False)
    dyn=[];sta=[]
    for i in range(0,len(a),384):
        t=a[i:i+384];st=s[i:i+384]
        g=torch.zeros_like(t);b=torch.zeros_like(st)
        for alpha in (np.arange(steps)+.5)/steps:
            av=(t*float(alpha)).requires_grad_()
            sv=(st*float(alpha)).requires_grad_()
            gx,gs=torch.autograd.grad(net(av,sv).sigmoid().sum(),[av,sv])
            g+=gx;b+=gs
        dyn.append((t*g/steps).numpy());sta.append((st*b/steps).numpy())
    return np.concatenate(dyn),np.concatenate(sta)

def explain_gru(z,pred,a,s,nets,raw,tree_rank):
    ids=z.test; x=a[ids];st=s[ids]
    allx=np.zeros(x.shape,dtype=float);alls=np.zeros(st.shape,dtype=float)
    rawpred=pred.GRU.to_numpy()
    names=z.names;labels=np.array(z.labels);p=len(names)
    seeds=[];baseline=0
    for seed,net in zip(SEEDS,nets):
        dx,ds=integrated_gradients(net,x,st)
        base=float(expit(logits(net,torch.zeros_like(x[:1]),torch.zeros_like(st[:1])))[0])
        baseline+=base/len(nets)
        d=dx.reshape(len(ids),6,4,p).sum(2)
        comb=np.column_stack([ds,d.sum(1)])
        completeness=np.abs(raw[seed-SEEDS[0],ids]-base-comb.sum(1))
        order=np.argsort(-np.abs(comb).mean(0))
        seeds.extend([dict(seed=seed,rank=i+1,feature=labels[j],mean_abs=np.abs(comb[:,j]).mean(),
                           mae=round(float(completeness.mean()),8)) for i,j in enumerate(order)])
        allx+=dx/len(nets);alls+=ds/len(nets)
    dynamic=allx.reshape(len(ids),6,4,p).sum(2)
    xcat=np.column_stack([alls,dynamic.sum(1)])
    completeness=np.abs(rawpred[ids]-baseline-xcat.sum(1))
    np.savez(P/'model_integrated_gradients.npz',attribution=allx,static=alls,base=baseline,rows=ids)
    write(seeds,'ig_seeds')
    write([dict(reference_probability=baseline,mae=completeness.mean(),p95=np.quantile(completeness,.95),
        max_error=completeness.max(),integration_steps=48,reference='zero of every transformed channel')],'ig_check')
    g=rank_boot(xcat,labels);write(g,'ig_rank')
    tier,bounds=raw_tiers(z,rawpred,'GRU')
    grouped_stats(tier[ids],xcat,labels,'ig_by_raw_tier')
    byhour=np.abs(dynamic).mean(0)
    hours=byhour.sum(1)
    write([dict(feature=nm,hour=h+1,mean_abs=byhour[h,j],mean_signed=dynamic[:,h,j].mean(),
           early_1_3=byhour[:3,j].sum(),late_4_6=byhour[3:,j].sum()) for j,nm in enumerate(names)
           for h in range(6)],'ig_time')
    write([dict(group=k,mean_sum_of_abs=v) for k,v in [('static',np.abs(alls).sum(1).mean()),
          ('dynamic',hours.sum()),('hours_1to3',hours[:3].sum()),('hours_4to6',hours[3:].sum())]],'ig_group')
    comp=tree_rank[['feature','mean_abs']].merge(g[['feature','mean_abs']],on='feature',suffixes=('_shap','_ig'))
    comp['rank_shap']=comp.mean_abs_shap.rank(ascending=False)
    comp['rank_ig']=comp.mean_abs_ig.rank(ascending=False)
    write(comp,'rank_compare')
    # Perturb one feature, preserving each held-out subject's complete measurement profile for that feature.
    def ensemble(b,t):
        return np.mean([expit(logits(m,b,t).astype(float)) for m in nets],axis=0)
    rng=np.random.default_rng(332)
    sub=rng.permutation(len(ids))[:min(1500,len(ids))]
    u=x[sub];v=st[sub];base_p=rawpred[ids[sub]]
    perm=rng.permutation(len(sub))
    impact=[]
    for j,label in enumerate(labels):
        inp=u.clone();dem=v.clone()
        if j<len(STATIC):
            dem[:,j]=v[perm,j]
        else:
            for col in range(j-len(STATIC),p*4,p):
                inp[:,:,col]=u[perm,:,col]
        diff=np.abs(ensemble(inp,dem)-base_p)
        impact.append(dict(feature=label,n=len(sub),mean_abs_delta=diff.mean(),p90=np.quantile(diff,.90)))
    tab=write(impact,'ig_perturbation').merge(g[['feature','mean_abs']],on='feature')
    corr=float(spearmanr(tab.mean_abs,tab.mean_abs_delta).statistic)
    write([dict(ig_vs_perturbation_rho=corr,
           shap_vs_ig_rho=spearmanr(comp.rank_shap,comp.rank_ig).statistic)],'ig_agreement')
    fig,axes=plt.subplots(2,2,figsize=(12.2,9),layout='constrained')
    ax=axes[0,0];title(ax,'A   GRU ensemble  |  integrated gradients');rankplot(ax,g,D)
    use=np.argsort(-byhour.sum(0))[:12]; ax=axes[0,1]
    title(ax,'B   Time-specific importance  |  probability')
    heat(fig,ax,byhour[:,use].T,np.array(names)[use])
    ax=axes[1,0];title(ax,'C   Relative importance of observed hours')
    ax.bar(np.arange(1,7),hours/max(hours.sum(),1e-8)*100,color=[B]*3+[D]*3)
    ax.set_xlabel('Hour after ICU entry');ax.set_ylabel('Share of dynamic attribution (%)')
    ax=axes[1,1];title(ax,'D   Rank concordance  |  static tree versus GRU')
    ax.scatter(comp.rank_shap,comp.rank_ig,s=28,alpha=.7,color=C)
    ax.plot([1,len(comp)],[1,len(comp)],ls='--',color=A,alpha=.55)
    ax.text(.98,.05,'Spearman rho = %.2f'%spearmanr(comp.rank_shap,comp.rank_ig).statistic,
            ha='right',va='bottom',transform=ax.transAxes,color=A)
    ax.set_xlabel('Static LightGBM · SHAP rank');ax.set_ylabel('GRU · integrated-gradient rank')
    savefig(fig,'Fig6')
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.6),layout='constrained')
    ax=axes[0];title(ax,'A   Attribution versus permutation sensitivity')
    ax.scatter(tab.mean_abs,tab.mean_abs_delta,color=C,alpha=.85)
    ax.text(.05,.95,'Spearman rho = %.2f'%corr,transform=ax.transAxes,va='top')
    ax.set_ylabel('Mean absolute change in predicted risk')
    ax.set_xlabel('Mean absolute integrated gradients')
    ax=axes[1];title(ax,'B   Feature rankings across ten fits')
    df=pd.DataFrame(seeds).pivot(index='feature',columns='seed',values='rank').loc[g.feature.iloc[:10]]
    im=ax.imshow(df,aspect='auto',cmap='YlOrBr_r',vmin=1)
    ax.set_xticks(range(10),[str(s) for s in SEEDS],rotation=45)
    ax.set_yticks(range(len(df)),df.index);fig.colorbar(im,ax=ax,label='Rank',shrink=.80)
    savefig(fig,'model_GRU_stability')
    ex=int(np.argsort(rawpred[ids])[len(ids)//2])
    fig,ax=plt.subplots(figsize=(7.7,5.5),layout='constrained')
    title(ax,'Local only  |  GRU temporal contributions, median-risk patient')
    dm=dynamic[ex][:,use].T;mm=max(1e-6,np.abs(dm).max())
    im=ax.imshow(dm,aspect='auto',cmap='RdBu_r',vmin=-mm,vmax=mm)
    ax.set_xticks(range(6),range(1,7));ax.set_xlabel('Hour after ICU entry')
    ax.set_yticks(range(len(use)),np.array(names)[use]);fig.colorbar(im,ax=ax,label='Signed probability contribution')
    savefig(fig,'model_individual_gru',True)
    return bounds

def architecture(z,raw):
    names=z.names;test=z.test
    legends={'v_':'Vitals','l_':'Labs','m_':'Therapies'}
    lrn=pd.read_csv(S/'model_learning.csv');gru=lrn[lrn.model=='GRU']
    n=z.n
    # Medication entries are zeros outside treatment; actual counts define documentation.
    coverage=(z.counts>0).mean(0).T
    meas=z.counts.sum(1)
    bins=np.stack([(meas==0).mean(0),(meas==1).mean(0),(meas==2).mean(0),(meas>=3).mean(0)])
    write([dict(feature=name,**{'h'+str(i+1):v for i,v in enumerate(vals)},
              zero=r[0],one=r[1],two=r[2],three_or_more=r[3],n=n)
              for name,vals,r in zip(names,coverage,bins.T)],'coverage')
    seed_rows=[]
    for i,se in enumerate(SEEDS):
        seed_rows.append(dict(seed=se,**metrics(z.y[test],raw[i,test])))
    sm=write(seed_rows,'seed_metrics')
    write(sm[['auc','ap','brier','logloss']].agg(['mean','std','min','max']).reset_index(names='quantity'),'seed_summary')
    fig=plt.figure(figsize=(12.3,9.3),layout='constrained')
    gs=fig.add_gridspec(3,2,height_ratios=[.48,1,1])
    ax=fig.add_subplot(gs[0,:]);ax.axis('off');title(ax,'A   Six-hour landmark  |  GRU pipeline')
    boxes=['Observed by 6 h\nVitals · labs · therapy','6 hourly steps\nValues · mask · gaps\nlog(1 + count)',
           'GRU cell\n32 hidden units','+ 8 static fields\n16 units · ReLU\n15% dropout','Sigmoid risk\nMean of 10 fits']
    for i,t in enumerate(boxes):
        ax.text(i*.20+.10,.49,t,ha='center',va='center',fontsize=9.3,transform=ax.transAxes,
             bbox=dict(boxstyle='round,pad=.70',fc=['#EDF3F7','#EBF6F1','#FAEDE7','#EDF3F7','#EBF6F1'][i],lw=.9,ec=[B,C,D,B,C][i]))
        if i:
            ax.annotate('',xy=(i*.20+.023,.49),xytext=(i*.20-.023,.49),xycoords='axes fraction',
                       arrowprops=dict(arrowstyle='-|>',lw=1.1,color=A))
    ax=fig.add_subplot(gs[1:,0]);title(ax,'B   Documented measurements by hour')
    heat(fig,ax,100*coverage,names,'Patients with a record (%)');ax.tick_params(axis='y',labelsize=7)
    for j in [1,2]:
        ax=fig.add_subplot(gs[j,1])
        for i,seed in enumerate(SEEDS):
            d=gru[gru.seed==seed]
            if j==1:ax.plot(d.iteration,d.fit_loss,color=B,alpha=.5,lw=1,label='Training' if not i else None)
            ax.plot(d.iteration,d.tune_loss if j==1 else d.tune_auc,color=D,alpha=.6,lw=1,label='Tuning' if not i else None)
        title(ax,'C   Loss traces across ten fits' if j==1 else 'D   Internal tuning discrimination')
        ax.set_ylabel('Log loss' if j==1 else 'AUROC');ax.set_xlabel('Epoch')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.15)
        if j==1:ax.legend()
    savefig(fig,'Fig5')
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,k,lab in zip(axes,['Static','Dynamic'],['A','B']):
        d=lrn[lrn.model==k]
        ax.plot(d.iteration,d.fit_loss,color=B,label='Training');ax.plot(d.iteration,d.tune_loss,color=D,label='Tuning')
        ax.axvline(int(d.iteration.iloc[d.tune_loss.argmin()]),color=A,ls='--',label='Min tuning loss')
        ax.set_xlabel('Boosting iteration');ax.set_ylabel('Log loss');ax.legend()
        title(ax,lab+'   '+k+' LightGBM')
    savefig(fig,'model_tree_learning')
    fig,axes=plt.subplots(1,2,figsize=(12,8.3),layout='constrained')
    ax=axes[0];title(ax,'A   Number of records per feature, first six hours')
    for i,lab in enumerate(['0','1','2','3+']):
        ax.barh(np.arange(len(names)),bins[i]*100,left=bins[:i].sum(0)*100,label=lab,color=['#d4dfe5',B,C,D][i])
    ax.set_yticks(range(len(names)),names,fontsize=7.5);ax.set_xlim(0,100)
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.08));ax.set_xlabel('Patients (%)')
    ax=axes[1];title(ax,'B   Test performance by fixed random seed')
    ax.scatter(sm.auc,range(10),label='AUROC',color=B)
    ax.scatter(sm.ap,range(10),label='Average precision',marker='s',color=D)
    ax.set_yticks(range(10),[str(s) for s in SEEDS]);ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.08))
    ax.set_xlabel('Discrimination');ax.grid(axis='x',alpha=.18)
    savefig(fig,'model_density_seeds')

def variant_plot(table):
    data=table[(table.model=='GRU')&(~table.study.isin(['ref','S13_early']))].copy()
    fig,axes=plt.subplots(1,3,figsize=(13,6.2),sharey=True,layout='constrained')
    aliases={'S06_no_antibiotics':'Omit antibiotics','S07_no_pressor':'Omit vasopressors',
             'S08_no_therapy':'Omit all treatments','S10_mean_imputation':'Mean imputation',
             'S14_no_explicit_frequency':'Omit counts','S15_charttime_relaxed':'Recorded measurement time',
             'G08_first_2h':'First 2 h','G08_first_4h':'First 4 h','G10_no_vitals':'Omit vital signs',
             'G11_no_labs':'Omit labs','G13_no_indicators':'Omit masks, gaps and counts',
             'G14_mask_count_only_plus_static':'Static + observation pattern',
             'G15_shuffled_steps':'Permute hourly profiles','G20_GRUD_like':'GRU with learned decay'}
    for ax,k,t in zip(axes,['delta_auc','delta_ap','delta_brier'],['A   AUROC','B   Average precision','C   Brier score']):
        col=data[k].to_numpy()
        ax.barh(range(len(col)),col,height=.6,color=[C if (x<0 if k=='delta_brier' else x>0) else D for x in col])
        ax.axvline(0,color=A,lw=.8)
        title(ax,t)
        ax.set_yticks(range(len(col)),[aliases.get(i,i) for i in data.study],fontsize=8.5)
        ax.set_xlabel('Change vs seed 3101')
        ax.tick_params(axis='x',labelrotation=25)
    savefig(fig,'model_GRU_ablation')

def stage6(z):
    pred,m,X,a,s,nets,raw=setup_explanation(z)
    print('Static and temporal explanations',flush=True)
    architecture(z,raw)
    tree,b=explain_tree(z,pred,m,X)
    e=explain_gru(z,pred,a,s,nets,raw,tree)
    write([b,e],'raw_tier_thresholds')
    table=variant_studies(z,pred,a,s,nets,raw)
    variant_plot(table)
    print('Supplemental analyses finished',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','explain','replay'])
    args=parser.parse_args()
    for path in (S,F):path.mkdir(exist_ok=True)
    cohort=Cohort()
    if args.stage=='fit':fit_main(cohort)
    elif args.stage=='replay':setup_explanation(cohort)
    else:stage6(cohort)
