"""Paired holdout evaluation. Run from project root with --stage main or --stage extra.
All predictions are made locally, outcomes are never used to choose the test cohort.
Do not distribute anything in private/. All source files are read-only to this module.
"""
import os
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.metrics import confusion_matrix, matthews_corrcoef
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator

OUT,FIG,PRIV=Path("summary"),Path("figs"),Path("private")
M=['LR','Static','Dynamic','GRU']
LAB=['Logistic','Static LGBM','Dynamic LGBM','GRU']
PAIRS=[(1,0),(2,1),(3,1),(3,2),(3,0)]
CAP=np.array([5,10,20,30,40,50])/100
TARGET=np.array([80,85,90,95])/100
NOM=np.array([75,80,85,90,95])/100
PT=np.arange(1,31)/100
RNGSEED=20261217
B=2000
EPS=1e-7
C=['#556575','#155B7C','#167765','#AD4E2C']
STYLE=['--','-','-.','-']
INK='#192F43'
PALE='#D6E1E8'
matplotlib.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#7892A3','axes.titleweight':'bold',
 'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
 'axes.labelsize':10,'axes.titlesize':11,'font.size':10,'legend.fontsize':8.6,
 'legend.frameon':False,'figure.facecolor':'white','axes.axisbelow':True,
 'axes.grid':False,'lines.linewidth':1.8})

def csvout(name,rows):
    data=pd.DataFrame(rows)
    assert not set(['rid','subject_id','stay_id','hadm_id']) & set(data.columns)
    data.to_csv(OUT/('eval_'+name+'.csv'),index=False,encoding='utf-8-sig',
                float_format='%.10g')

def clean(x):
    return np.clip(np.asarray(x,dtype=float),EPS,1-EPS)

def div(x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    return np.divide(x,y,out=np.full_like(x,np.nan),where=y!=0)

def interval(v):
    v=np.asarray(v)
    arr=v[1:][np.isfinite(v[1:])]
    # Undefined bootstrap statistics remain missing. Do not print a CI from a few successful draws.
    q=np.percentile(arr,[2.5,97.5]) if len(arr)>=max(1,.90*(len(v)-1)) and np.isfinite(v[0]) else [np.nan,np.nan]
    return {'value':v[0],'lo':q[0],'hi':q[1],'valid_b':len(arr)}

def calib(w,y,p,slope=True):
    """Unpenalized offset calibration or joint intercept + slope by grouped Newton steps."""
    X=logit(clean(p))
    center=X.mean() if slope else 0.
    x=X-center
    b=len(w)
    a=np.full(b,center,dtype=float)
    t=np.ones(b)
    target=w@y
    ok=(target>0)&(target<w.sum(axis=1))
    for i in range(45):
        pred=expit(a[:,None]+t[:,None]*x)
        grad=(y-pred)*w
        h=w*pred*(1-pred)
        aa=h.sum(axis=1); ga=grad.sum(axis=1)
        if slope:
            ab=h@x;bb=h@(x*x);gb=grad@x
            det=aa*bb-ab*ab
            ok=ok&(det>1e-11)
            det=np.where(ok,det,1.)
            da=(bb*ga-ab*gb)/det
            dt=(aa*gb-ab*ga)/det
        else:
            ok=ok&(aa>1e-10)
            da=ga/np.where(ok,aa,1.)
            dt=np.zeros(b)
        step=np.where(ok,np.maximum(np.abs(da),np.abs(dt)),0.)
        a+=np.where(ok,da/np.maximum(1.,step/3),0.)
        t+=np.where(ok,dt/np.maximum(1.,step/3),0.)
        if step.max()<1e-8:break
    ok=ok&(step<1e-6)
    return np.where(ok,a-t*center,np.nan),np.where(ok,t,np.nan)

def recal(y,p):
    if len(np.unique(y))!=2:
        raise RuntimeError("Calibration split has only one outcome class")
    w=np.ones((1,len(y)))
    a,b=calib(w,y,p)
    if np.isfinite(b[0]) and b[0]>0:
        return a[0],b[0],'logit'
    a,b=calib(w,y,p,False)
    if not np.isfinite(a[0]):raise ValueError("No estimable offset")
    return a[0],1.,'offset'

def target_cut(y,p,t):
    # Highest cutoff with empirical sensitivity >= t. Ties included as a group.
    x=np.sort(p[y==1])[::-1]
    return x[np.ceil(t*len(x)-1e-10).astype(int)-1]

def conformal_cut(s,c):
    rank=int(np.ceil((len(s)+1)*c-1e-10))
    return np.sort(s)[rank-1] if rank<=len(s) else np.inf

def conformal(y0,p0,y,p,c):
    q0=conformal_cut(p0[y0==0],c);q1=conformal_cut(1-p0[y0==1],c)
    inc0=p<=q0; inc1=(1-p)<=q1
    state=inc0.astype(int)+2*inc1.astype(int)
    hit=np.where(y==1,inc1,inc0)
    return state,hit,q0,q1

def calibration_kernel(p):
    x=logit(clean(p))
    grid=np.linspace(*np.quantile(x,[.025,.975]),35)
    scale=min(np.std(x),np.subtract(*np.percentile(x,[75,25]))/1.349)
    h=max(.12,.90*scale*len(x)**(-.2))
    return expit(grid),h,np.exp(-.5*((x[:,None]-grid)/h)**2)

def confusion(tp,fp,pos,neg):
    fn=pos-tp;tn=neg-fp;N=pos+neg
    sens=div(tp,pos);spec=div(tn,neg)
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,sensitivity=sens,specificity=spec,
        ppv=div(tp,tp+fp),npv=div(tn,tn+fn),accuracy=(tp+tn)/N,
        bal_accuracy=(sens+spec)*.5,f1=div(2*tp,2*tp+fn+fp),
        mcc=div(tp*tn-fp*fn,np.sqrt((tp+fp)*pos*neg*(tn+fn))),
        lr_pos=div(sens,1-spec),lr_neg=div(1-sens,spec),nne=div(tp+fp,tp),
        alerts100=(tp+fp)*100/N,true100=tp*100/N,false100=fp*100/N,miss100=fn*100/N)

def weighted_stats(y,p,w,cuts=None,kernel=None):
    """One vectorized batch of bootstrap frequency weights, exact ties for AUC/AP."""
    N=w.sum(axis=1)
    pos=w@y;neg=N-pos;rate=pos/N
    ind=np.argsort(-p,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(p[ind])),len(p)-1]
    z=w[:,ind]
    # Positives and total observations at the end of each group of equal scores
    c=np.cumsum(z,axis=1)[:,ends]
    a=np.cumsum(z*y[ind],axis=1)[:,ends]
    da=np.diff(a,axis=1,prepend=0.)
    below=neg[:,None]-(c-a)
    dn=np.diff(c-a,axis=1,prepend=0.)
    auc=div((da*(below+.5*dn)).sum(axis=1),pos*neg)
    ap=div((da*a/np.maximum(1.,c)).sum(axis=1),pos)
    loss=w@((y-p)**2)/N
    citl=calib(w,y,p,False)[0]
    intercept,slope=calib(w,y,p)
    pp=clean(p)
    small=dict(auroc=auc,ap=ap,brier=loss,scaled_brier=1-div(loss,rate*(1-rate)),
        oe=div(pos,w@p),logloss=-(w@(y*np.log(pp)+(1-y)*np.log1p(-pp)))/N,
        citl=citl,intercept=intercept,slope=slope)
    result={'metrics':small}
    if cuts is None:return result
    allcuts=np.r_[cuts,PT]
    # Fixed thresholds, positive for risk >= threshold
    k=np.searchsorted(-p[ind[ends]],-allcuts,side='right')
    tp=np.column_stack((np.zeros(len(w)),a))[:,k]
    total=np.column_stack((np.zeros(len(w)),c))[:,k]
    op=confusion(tp,total-tp,pos[:,None],neg[:,None])
    result['sens']={key:v[:,:len(cuts)] for key,v in op.items()}
    d={key:v[:,len(cuts):] for key,v in op.items()}
    odds=PT/(1.-PT)
    d['nb']=(d['tp']-d['fp']*odds)/N[:,None]
    d['all']=rate[:,None]-(1-rate[:,None])*odds
    d['nb_vs_all']=d['nb']-d['all']
    d['avoided100']=100*d['nb_vs_all']/odds
    result['grid']=d
    # Fractional review expectations at capacity boundaries, even on ties.
    starts=np.diff(c,axis=1,prepend=0.)
    cap=np.maximum(1,np.floor(N[:,None]*CAP+.5))
    ix=np.arange(len(w))
    counts=[]
    for goal in cap.T:
        j=(c>=goal[:,None]).argmax(axis=1)
        counts.append(a[ix,j]-da[ix,j]*((c[ix,j]-goal)/starts[ix,j]))
    counts=np.array(counts).T
    result['cap']=dict(review_n=cap,expected_tp=counts,capture=div(counts,pos[:,None]),
        ppv=counts/cap,nne=div(cap,counts),lift=div(counts/cap,rate[:,None]),
        gain=div(counts,pos[:,None])-cap/N[:,None])
    if kernel is not None:
        result['smooth']=dict(observed=div((w*y)@kernel,w@kernel))
    return result

def collect(y,p,cuts=None,draws=B,seed=RNGSEED):
    """Reset seed per model on identical row order so each row of a contrast is paired."""
    rg=np.random.default_rng(seed)
    n=len(y)
    grid,h,K=calibration_kernel(p) if cuts is not None else (None,None,None)
    pieces={}
    batch=max(4,min(64,240000//n))
    for b in range(0,draws+1,batch):
        w=np.empty((min(batch,draws+1-b),n))
        for j in range(len(w)):
            w[j]=1 if b+j==0 else np.bincount(rg.integers(n,size=n),minlength=n)
        chunk=weighted_stats(y,p,w,cuts,K)
        for section,values in chunk.items():
            for name,v in values.items():
                pieces.setdefault(section,{}).setdefault(name,[]).append(v)
    return {k:{a:np.concatenate(q,axis=0) for a,q in sub.items()} for k,sub in pieces.items()},grid,h

def holdout():
    d=pd.read_csv(PRIV/'cohort.csv',dtype={'rid':str})
    v=pd.read_csv(PRIV/'pred.csv',dtype={'rid':str})
    assert d.rid.is_unique and v.rid.is_unique and d.rid.notna().all()
    assert set(v.rid)==set(d.rid)
    v=v.set_index('rid').loc[d.rid].reset_index()
    assert (d['split']==v['split']).all() and (d.y==v.y).all()
    assert set(d['split'])=={'fit','tune','cal','conf','test'}
    assert set(d.y)=={0,1} and set(M)<=set(v.columns)
    d[M]=v[M]
    # Only calibration, conformal and test sets enter the evaluation.
    parts=[]
    for split in ['cal','conf','test']:
        q=d.loc[d.split.eq(split)].reset_index(drop=True)
        assert q[M].notna().all().all() and (q[M].min().min()>=0) and (q[M].max().max()<=1)
        assert q.y.nunique()==2, 'One-class '+split
        parts.append(q)
    return parts,d.loc[d.split.eq('fit')].reset_index(drop=True)

def prepare():
    (ca,co,t),fit=holdout()
    model={}
    for m in M:
        a,b,method=recal(ca.y.to_numpy(float),ca[m].to_numpy())
        transform=lambda d:expit(a+b*logit(clean(d[m].to_numpy())))
        p0,p1,p=map(transform,(ca,co,t))
        cuts=target_cut(ca.y.to_numpy(),p0,TARGET)
        hi=float(np.quantile(p0,.8))
        # Do not force artificial tiers on crossed cutoffs.
        tier=(np.where(p>=hi,2,np.where(p>=cuts[2],1,0)) if hi>cuts[2]
              else np.where(p>=cuts[2],2,0))
        model[m]=dict(a=a,b=b,method=method,p=p,cut=cuts,highcut=hi,tier=tier,
            three=hi>cuts[2],p1=p1,raw=t[m].to_numpy(),fit=fit[m].to_numpy(),
            fit_y=fit.y.to_numpy())
    return ca,co,t,model

def panel(ax,title,x=None,y=None):
    ax.set_title(title,loc='left',pad=10)
    ax.set_xlabel(x or ''); ax.set_ylabel(y or '')
    ax.grid(axis='y',color=PALE,lw=.6)
    ax.tick_params(length=2,pad=4)

def trace(ax,i,x,y,label=None,**kwargs):
    ax.plot(x,y,ls=STYLE[i],color=C[i],label=label or LAB[i],**kwargs)

def canvas(rows=1,cols=2,w=10.8,h=4.4):
    fig,axes=plt.subplots(rows,cols,figsize=(w,h),layout='constrained',squeeze=False)
    fig.set_constrained_layout_pads(hspace=.09,wspace=.055,h_pad=.09,w_pad=.09)
    return fig,axes.ravel()

def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=280,pad_inches=.05,facecolor="white")
    plt.close(fig)

def legend(ax,where='best',**kwargs):
    ax.legend(loc=where,**kwargs)

def models_legend(ax,n=2):
    handles=[Line2D([0],[0],color=C[i],ls=STYLE[i],lw=2,label=LAB[i]) for i in range(4)]
    ax.legend(handles=handles,loc='best',ncol=n)

def dic_row(records,info,values):
    records.extend([{**info,'metric':k,**interval(v)} for k,v in values.items()])

def clinical_descr(g):
    out=dict(n=len(g),events=int(g.y.sum()),event_rate=g.y.mean())
    for k in ['age','male','dm','hf','ckd','bmi','miss','early','prior','pressor',
              'krt','icu_death','hosp_death','icu_days','hosp_days','sofa','lab_count','death24']:
        x=g[k].dropna()
        out[k+'_den']=len(x)
        if k in ('age','bmi','miss','sofa','icu_days','hosp_days','lab_count'):
            for a,z in zip(['q25','median','q75'],x.quantile([.25,.5,.75])):
                out[k+'_'+a]=z
        else:
            out[k+'_yes']=x.sum()
            out[k+'_rate']=x.mean()
    for s in [2,3]:
        out['stage'+str(s)]=int(g.stage.eq(s).sum())
    return out

def wilson(k,n):
    if n==0:return np.nan,np.nan
    z=1.959964
    x=(k/n+z*z/2/n)/(1+z*z/n)
    r=z*np.sqrt(k/n*(1-k/n)/n+z*z/4/n**2)/(1+z*z/n)
    return x-r,x+r

def tiers_and_conformal(co,t,model):
    yy=t.y.to_numpy()
    tiers=[];sets=[];desc=[];bins=[]
    for m,q in model.items():
        p=q['p']
        for typ,score in [('raw',q['raw']),('recalibrated',p)]:
            br=np.unique(np.quantile(score,np.arange(.1,1,.1)))
            ids=np.digitize(score,br)
            for i,a in enumerate(np.unique(ids),start=1):
                mask=ids==a;N=mask.sum();k=yy[mask].sum()
                l,h=wilson(k,N)
                bins.append(dict(model=m,method=typ,group=i,n=N,events=k,mean_pred=score[mask].mean(),
                                 observed=k/N,lo=l,hi=h))
        for j,category in enumerate(['lower','enhanced','high']):
            ix=q['tier']==j
            if not ix.any():continue
            low,high=wilson(yy[ix].sum(),ix.sum())
            tiers.append(dict(model=m,tier=category,mean_pred=p[ix].mean(),lo=low,hi=high,
                              **clinical_descr(t[ix])))
        for c in NOM:
            state,hit,q0,q1=conformal(co.y.to_numpy(),q['p1'],yy,p,c)
            single=(state==1)|(state==2)
            ixes=[('all','all',np.ones(len(t),bool))]
            if np.isclose(c,.9):
                for i,name in enumerate(['lower','enhanced','high']):
                    ixes.append(('tier',name,q['tier']==i))
                for name,g in t.groupby('era',dropna=False):
                    ixes.append(('era',str(name),np.isin(t.index,g.index)))
                for i,name in enumerate(['empty','negative','positive','both']):
                    ix=state==i
                    if ix.sum():
                        desc.append(dict(model=m,prediction_set=name,
                                         mean_pred=p[ix].mean(),**clinical_descr(t[ix])))
            for by,level,ix in ixes:
                n=int(ix.sum())
                if n<1:continue
                lo,hi=wilson(hit[ix].sum(),n)
                r=dict(model=m,nominal=c,by=by,category=level,n=n,events=yy[ix].sum(),
                    q0=q0,q1=q1,coverage=hit[ix].mean(),lo=lo,hi=hi,singleton=single[ix].mean(),
                    single_n=single[ix].sum(),single_accuracy=div(hit[ix&single].sum(),single[ix].sum()).item())
                for j,key in enumerate(['empty','negative','positive','both']):
                    x=ix&(state==j)
                    r[key]=x.sum()/n
                    r[key+'_risk']=div(yy[x].sum(),x.sum()).item()
                for j in (0,1):
                    x=ix&(yy==j)
                    r['coverage'+str(j)]=div(hit[x].sum(),x.sum()).item()
                sets.append(r)
    csvout('deciles',bins);csvout('risk_tiers',tiers)
    csvout('conformal',sets);csvout('set_profiles',desc)
    return pd.DataFrame(tiers),pd.DataFrame(sets),pd.DataFrame(bins)


def curve_pair(ax,bx,y,model,selected=range(4),raw=False):
    panel(ax,'A   ROC','False-positive rate','Sensitivity')
    panel(bx,'B   Precision–recall','Recall','Precision')
    ax.plot([0,1],[0,1],color='#A4ABB4',lw=1.1,ls=':')
    bx.axhline(y.mean(),color='#A4ABB4',ls=':',lw=1.1,label='Prevalence %.3f'%y.mean())
    for i in selected:
        p=model[M[i]]['raw' if raw else 'p']
        x,z,_=roc_curve(y,p)
        precision,recall,_=precision_recall_curve(y,p)
        # Connect tied-score ROC endpoints linearly to match the half-credit AUC.
        trace(ax,i,x,z,LAB[i]+'  %.3f'%roc_auc_score(y,p))
        trace(bx,i,recall,precision,LAB[i]+'  %.3f'%average_precision_score(y,p),drawstyle='steps-post')
    for a,loc in zip([ax,bx],['lower right','upper right']):
        a.set(xlim=(0,1),ylim=(0,1.02))
        legend(a,loc)

def bands(v):
    q=np.nanpercentile(v[1:],[2.5,97.5],axis=0)
    q[:,np.isfinite(v[1:]).mean(axis=0)<.90]=np.nan
    return q

def plotcal(ax,stats,selected,show_ci=True,letter='A',raw=False,ci=None):
    cap=.05
    for i in selected:
        q=stats[M[i]]
        x=q['grid']
        y=q['smooth']['observed']
        cap=max(cap,np.max(x),np.nanmax(y[0]))
        trace(ax,i,x,y[0])
        if show_ci:
            l,h=bands(y) if ci is None else ci
            ax.fill_between(x,l,h,color=C[i],alpha=.12,lw=0)
            cap=max(cap,np.nanmax(h))
    cap=min(1.,cap*1.08)
    ax.plot([0,cap],[0,cap],ls=':',lw=1.15,color='#778A96')
    panel(ax,letter+'   Calibration','Predicted risk','Observed risk')
    ax.set(xlim=(0,cap),ylim=(0,cap))
    legend(ax,'best')

def plotdca(ax,stats,selected,letter='B',show_ci=False,ci=None):
    nb=stats[M[0]]['grid_stats']
    panel(ax,letter+'   Decision curves','Risk threshold','Net benefit per 100')
    ax.axhline(0,color='#778A96',lw=1.,label='Review none')
    ax.plot(PT,100*nb['all'][0],ls=':',lw=1.4,color='#778A96',label='Review all')
    minimum=.0
    for i in selected:
        z=stats[M[i]]['grid_stats']['nb']*100
        minimum=min(minimum,z[0].min())
        trace(ax,i,PT,z[0])
        if show_ci:
            low,high=bands(z) if ci is None else 100*np.asarray(ci)
            ax.fill_between(PT,low,high,color=C[i],alpha=.12,lw=0)
    ax.set(xlim=(PT[0],PT[-1]))
    ax.set_ylim(bottom=max(ax.get_ylim()[0],min(-1.5,minimum-.5)))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    legend(ax,'upper right',ncol=1)

def fig_main(y,model,stats,tiers,sets,bins):
    fig,(a,b)=canvas()
    curve_pair(a,b,y,model)
    save(fig,'Fig2')
    fig,(a,b)=canvas()
    fit_model={m:{'p':q['fit']} for m,q in model.items()}
    curve_pair(a,b,model[M[0]]['fit_y'],fit_model)
    legend(b,'lower left',ncol=1,bbox_to_anchor=(0.,.10))
    a.set_title('A   Apparent ROC in fitting subset',loc='left')
    b.set_title('B   Apparent precision–recall in fitting subset',loc='left')
    save(fig,'eval_apparent')
    fig,(a,b)=canvas()
    plotcal(a,stats,range(4));plotdca(b,stats,range(4))
    save(fig,'Fig3')
    for i,m in enumerate(M):
        fig,axes=canvas(2,2,h=8)
        curve_pair(*axes[:2],y,model,[i])
        plotcal(axes[2],stats,[i],True,'C')
        plotdca(axes[3],stats,[i],'D',True)
        save(fig,'eval_validation_'+m)
    fig,axes=canvas(2,2,h=7.6)
    for i,m in enumerate(M):
        ax=axes[i]
        for key,col,label in [('raw','#857788','Raw'),('recalibrated',C[i],'Recalibrated')]:
            data=bins.query('model==@m and method==@key')
            x=data.mean_pred;z=data.observed
            yerr=np.stack([np.maximum(z-data.lo,0),np.maximum(data.hi-z,0)])
            ax.errorbar(x,z,yerr=yerr,color=col,marker='o',ms=4,label=label,capsize=2,lw=1.3)
        cap=max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([0,cap],[0,cap],':',lw=1.,color='#7892A3')
        ax.set(xlim=(0,cap),ylim=(0,cap))
        panel(ax,'ABCD'[i]+'   '+LAB[i],'Mean predicted risk','Observed risk (95% CI)')
        legend(ax,'upper left')
    save(fig,'eval_deciles')
    fig,axes=canvas(2,2,h=6.6)
    for i,m in enumerate(M):
        ax=axes[i];p=model[m]['p']
        xx=np.linspace(0,min(1,p.max()+.02),25)
        for outcome,cl,label in [(0,'#9AAAB9','No event'),(1,C[i],'Event')]:
            vals=p[y==outcome]
            ax.hist(vals,bins=xx,weights=np.ones(len(vals))*100/len(vals),
                    color=cl,histtype='stepfilled',alpha=.57,label=label)
        panel(ax,'ABCD'[i]+'   '+LAB[i],'Predicted risk','Within-class share (%)')
        legend(ax)
    save(fig,'eval_distribution')
    fig,axes=canvas(2,2,h=7.1)
    for i,m in enumerate(M):
        ax=axes[i];s=stats[m]['grid_stats']
        ax.fill_between(PT,s['true100'][0],s['alerts100'][0],color=PALE)
        ax.plot(PT,s['alerts100'][0],color=C[i],label='Flagged')
        ax.plot(PT,s['true100'][0],ls='--',color=INK,label='True positives')
        panel(ax,'ABCD'[i]+'   '+LAB[i],'Risk threshold','Patients per 100')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(bottom=0)
        legend(ax)
    save(fig,'eval_impact')
    fig,axes=canvas(2,2,h=7.3)
    for i,m in enumerate(M):
        ax=axes[i];s=stats[m]['grid_stats']
        for k,label,color,ls in [('true100','Detected',C[i],'-'),('false100','False alert','#777A92','--'),
                                 ('miss100','Missed','#913242','-.')]:
            ax.plot(PT,s[k][0],label=label,color=color,ls=ls)
        panel(ax,'ABCD'[i]+'   '+LAB[i],'Risk threshold','Patients per 100')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(bottom=0)
        legend(ax)
    save(fig,'eval_workload')
    fig,(a,b,c,d)=canvas(2,2,h=8.1)
    panel(a,'A   Risk tiers','Review priority','Observed risk')
    panel(b,'B   Review capacity','Patients reviewed per 100','Proportion of events detected')
    panel(c,'C   Alert burden','Risk threshold','False alerts per 100')
    panel(d,'D   Target sensitivity','Development target','Alerts per 100 at validation')
    b.plot(CAP*100,CAP,color='#7D929F',ls=':',label='Random selection')
    for i,m in enumerate(M):
        tier=tiers.loc[tiers.model==m].set_index('tier').reindex(['lower','enhanced','high'])
        zz=tier.event_rate.to_numpy()
        bars=np.array([np.maximum(0,zz-tier.lo.to_numpy()),np.maximum(0,tier.hi.to_numpy()-zz)])
        a.errorbar(np.arange(3)+(i-1.5)*.115,zz,yerr=bars,fmt='o',ms=5,lw=1.3,color=C[i],
                   label=LAB[i],capsize=2)
        trace(b,i,CAP*100,stats[m]['cap']['capture'][0],marker='o',ms=4)
        trace(c,i,PT,stats[m]['grid_stats']['false100'][0])
        trace(d,i,TARGET,stats[m]['sens']['alerts100'][0],marker='o',ms=4)
    a.set_xticks(range(3),['Lower','Enhanced','High'])
    a.set_ylim(bottom=0);legend(a,'upper left',ncol=1)
    b.set(xlim=(4,51),ylim=(0,1.01))
    c.xaxis.set_major_formatter(PercentFormatter(1))
    d.set_xticks(TARGET,[str(int(100*x))+'%' for x in TARGET]);d.set(ylim=(0,102))
    a.yaxis.set_major_formatter(PercentFormatter(1)); b.yaxis.set_major_formatter(PercentFormatter(1))
    legend(b,'lower right',ncol=1);legend(c);legend(d,'lower right')
    save(fig,'Fig7')
    fig,axes=canvas(2,2,h=7.4)
    for j,(label,stat) in enumerate(zip(['Stage 2–3 AKI','Kidney replacement','ICU death','Hospital death'],
                                        ['event_rate','krt_rate','icu_death_rate','hosp_death_rate'])):
        ax=axes[j]
        for i,m in enumerate(M):
            values=tiers.loc[tiers.model==m].set_index('tier').reindex(['lower','enhanced','high'])
            trace(ax,i,np.arange(3),values[stat],marker='o',ms=5)
        ax.set_xticks(range(3),['Lower','Enhanced','High'])
        ax.set(xlim=(-.15,2.15),ylim=(0,max(.05,ax.get_ylim()[1]*1.15)))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        panel(ax,'ABCD'[j]+'   '+label,'Review priority','Observed risk')
        legend(ax,'best',ncol=1)
    save(fig,'eval_prognosis')
    fig,axes=canvas(2,2,h=7.6)
    for ax,k,title in zip(axes,['sensitivity','ppv','nne','specificity'],
                          ['A   Sensitivity','B   Positive predictive value','C   Reviews per event detected','D   Specificity']):
        for i,m in enumerate(M):trace(ax,i,PT,stats[m]['grid_stats'][k][0])
        panel(ax,title,'Risk threshold',k.upper() if k=='nne' else 'Proportion')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        if k!='nne':ax.set(ylim=(0,1.02))
        legend(ax)
    save(fig,'eval_thresholds')
    fig,axes=canvas(2,2,h=7.8)
    for ax,k,name in zip(axes,['capture','ppv','nne','lift'],
            ['A   Proportion of events detected','B   Positive predictive value',
             'C   Reviews per event detected','D   Lift relative to random selection']):
        for i,m in enumerate(M):
            z=stats[m]['cap'][k]
            trace(ax,i,CAP*100,z[0],marker='o',ms=3)
        panel(ax,name,'Patients reviewed per 100',k.upper() if k=='nne' else 'Lift' if k=='lift' else 'Proportion')
        if k in ['capture','ppv']:ax.set(ylim=(0,1.02))
        legend(ax,ncol=1)
    save(fig,'eval_capacity')
    fig,axes=canvas(2,2,w=11.9,h=7.5)
    for ax,(section,k,z,label) in zip(axes,[
            ('metrics','auroc',None,'A   Δ AUROC'),('metrics','ap',None,'B   Δ Average precision'),
            ('metrics','brier',None,'C   Δ Brier score'),('cap','capture',2,'D   Δ Capture at 20% capacity')]):
        for j,(u,v) in enumerate(PAIRS):
            s=stats[M[u]][section][k]-stats[M[v]][section][k]
            row=interval(s if z is None else s[:,z])
            ax.hlines(j,row['lo'],row['hi'],color=C[u],lw=2.)
            ax.scatter(row['value'],j,color=C[u],s=35,zorder=3)
        ax.axvline(0,color='#80939E',ls=':',lw=1.2)
        ax.set_yticks(range(len(PAIRS)),[LAB[u]+' − '+LAB[v] for u,v in PAIRS],fontsize=8.8)
        ax.set_ylim(len(PAIRS)-.5,-.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        panel(ax,label,'Paired difference (95% CI)')
    save(fig,'Fig8')
    fig,(a,b,c,d)=canvas(2,2,h=8)
    allsets=sets[sets.by=='all']
    panel(a,'A   Coverage','Nominal coverage','Observed coverage')
    a.plot(NOM,NOM,':',color='#7892A3')
    panel(b,'B   Class-specific coverage at 90%','Outcome class','Observed coverage')
    b.axhline(.9,color='#7892A3',ls=':')
    panel(c,'C   Prediction set composition at 90%','','Percentage of patients')
    panel(d,'D   Efficiency','Nominal coverage','Single-label predictions')
    for i,m in enumerate(M):
        q=allsets[allsets.model==m]
        trace(a,i,NOM,q.coverage,marker='o',ms=3)
        q90=q[np.isclose(q.nominal,.9)].iloc[0]
        b.scatter([-.15+i*.1,.85+i*.1],[q90.coverage0,q90.coverage1],color=C[i],s=32,label=LAB[i])
        trace(d,i,NOM,q.singleton,marker='o',ms=3)
    q90=allsets[np.isclose(allsets.nominal,.9)]
    last=np.zeros(4)
    for name,col in zip(['negative','positive','both','empty'],['#1A709D','#BF6129','#96B7BE','#9C7796']):
        y0=q90.set_index('model').loc[M,name].to_numpy()*100
        c.bar(range(4),y0,bottom=last,width=.63,color=col,label=name.title())
        last+=y0
    c.set_xticks(range(4),['LR','Static','Dynamic','GRU'])
    c.set_ylim(0,120);c.set_yticks([0,25,50,75,100])
    c.legend(loc='upper center',ncol=4,columnspacing=.8,handlelength=1.1)
    b.set_xticks([0,1],['No event','Event']);b.set(xlim=(-.5,1.5))
    for x in (a,d):
        x.set_xticks(NOM);x.xaxis.set_major_formatter(PercentFormatter(1))
    for x in (a,b,d):x.yaxis.set_major_formatter(PercentFormatter(1))
    legend(a);legend(d)
    save(fig,'Fig9')

def main_analysis():
    ca,co,t,model=prepare()
    y=t.y.to_numpy(float)
    meta=[];perf=[];contrasts=[];curve_rows=[];sens=[];capac=[];smooth=[]
    stats={}
    for m in M:
        print('Bootstrap',m,flush=True)
        q=model[m]
        inf=dict(model=m,n=len(y),events=int(y.sum()))
        raw=collect(y,q['raw'])[0]['metrics']
        dic_row(perf,{**inf,'method':'raw'},raw)
        meta.append({**inf,'cal_n':len(ca),'cal_events':ca.y.sum(),'conf_n':len(co),
                  'conf_events':co.y.sum(),'intercept':q['a'],'slope':q['b'],'method':q['method'],
                  'lower_cut':q['cut'][2],'upper_cut':q['highcut'],'three_tiers':int(q['three'])})
        st,g,h=collect(y,q['p'],q['cut'])
        st['grid_stats']=st.pop('grid')
        st['grid']=g
        stats[m]=st
        dic_row(perf,{**inf,'method':'recalibrated'},st['metrics'])
        for key,T,rows in [('sens',TARGET,sens),('cap',CAP,capac),('grid_stats',PT,curve_rows)]:
            v=st[key]
            for j,x in enumerate(T):
                meta2={'model':m,'setting':x}
                if key=='sens':meta2['risk_cut']=q['cut'][j]
                dic_row(rows,meta2,{k:v0[:,j] for k,v0 in v.items()})
        for j,x in enumerate(g):
            smooth.append({'model':m,'prediction':x,'logit_bandwidth':h,
                           **interval(st['smooth']['observed'][:,j])})
    for i,j in PAIRS:
        l,r=M[i],M[j];s=stats[l];d=stats[r]
        for group,ks,T in [('metrics',['auroc','ap','brier','citl','slope','oe','logloss'],[None]),
                ('cap',['capture','ppv','nne'],CAP),
                ('sens',['sensitivity','alerts100','false100','ppv'],TARGET),
                ('grid_stats',['nb','avoided100'],PT)]:
            for k in ks:
                x=s[group][k]-d[group][k]
                for z,f in enumerate(T):
                    contrasts.append(dict(left=l,right=r,scenario=group,metric=k,setting=f,
                                          **interval(x if f is None else x[:,z])))
    csvout('metrics',perf);csvout('contrasts',contrasts);csvout('clinical_thresholds',curve_rows)
    csvout('calibration',meta);csvout('capacity',capac);csvout('fixed_sens',sens);csvout('smooth',smooth)
    tiers,sets,bins=tiers_and_conformal(co,t,model)
    print('Drawing validation figures',flush=True)
    fig_main(y,model,stats,tiers,sets,bins)
    review_main(t,model,stats,perf,contrasts,bins,tiers,sets,capac,sens,curve_rows)


def equal(x,y,msg,tol=2.e-8):
    if not np.allclose(x,y,atol=tol,rtol=tol,equal_nan=True):
        raise AssertionError(msg)

def review_main(t,model,stats,perf,contrasts,bins,tiers,sets,capac,sens,curve_rows):
    """Pass A uses independent metric routines. Pass B uses conservation & invariance checks."""
    y=t.y.to_numpy(int)
    n=len(y)
    for m,q in model.items():
        for meth,key in [('raw','raw'),('recalibrated','p')]:
            a={r['metric']:r['value'] for r in perf if r['model']==m and r['method']==meth}
            p=q[key]
            equal(a['auroc'],roc_auc_score(y,p),'AUC')
            equal(a['ap'],average_precision_score(y,p),'AP')
            equal(a['brier'],np.mean((p-y)**2),'Brier')
            equal(a['oe'],y.sum()/p.sum(),'O/E')
            X=logit(clean(p))
            if np.isfinite(a['slope']):
                e=y-expit(a['intercept']+a['slope']*X)
                equal([e.mean(),(e*X).mean()],0.,'joint calibration score')
            equal(np.mean(y-expit(a['citl']+X)),0.,'offset calibration score')
        for j,cut in enumerate(q['cut']):
            flagged=(q['p']>=cut).astype(int)
            tn,fp,fn,tp=confusion_matrix(y,flagged,labels=[0,1]).ravel()
            g=stats[m]['sens']
            equal([g[k][0,j] for k in ['tn','fp','fn','tp']],[tn,fp,fn,tp],'confusion')
            if 0<flagged.sum()<n:
                equal(g['mcc'][0,j],matthews_corrcoef(y,flagged),'MCC')
        for j,cap in enumerate(CAP):
            need=max(1,int(np.floor(cap*n+.5)))
            cut=np.sort(q['p'])[-need]
            above=q['p']>cut
            boundary=q['p']==cut
            detected=y[above].sum()+y[boundary].mean()*(need-above.sum())
            equal(stats[m]['cap']['capture'][0,j],detected/y.sum(),'capacity')
        for j,x in enumerate(PT):
            binary=q['p']>=x
            net=(binary*(y-(1-y)*x/(1-x))).mean()
            equal(stats[m]['grid_stats']['nb'][0,j],net,'net benefit')
    notes=['A passed: sklearn AUROC/AP/confusion/MCC, direct Brier, O/E, logistic scores, capacity ties, 30 thresholds.']
    for m in M:
        for _,sub in bins[bins.model==m].groupby('method'):
            assert sub.n.sum()==n and sub.events.sum()==y.sum()
        tr=tiers[tiers.model==m]
        assert tr.n.sum()==n and tr.events.sum()==y.sum()
        for _,r in sets[sets.model==m].iterrows():
            equal(sum([r[k] for k in ['negative','positive','both','empty']]),1,'set exhaustion')
            if 0<r.events<r.n:
                equal(r.coverage,(r.coverage1*r.events+r.coverage0*(r.n-r.events))/r.n,'class coverage')
        allsets=sets[(sets.model==m)&(sets.by=='all')].sort_values('nominal')
        assert len(allsets)==5 and (np.diff(allsets.coverage)>=-1e-9).all()
        assert np.all(np.diff(stats[m]['cap']['capture'],axis=1)>=-1.e-10)
        assert np.all(np.diff(stats[m]['grid_stats']['alerts100'],axis=1)<=1.e-10)
        assert np.all(np.diff(stats[m]['sens']['alerts100'],axis=1)>=-1.e-10)
        assert np.all(stats[m]['cap']['capture']<=1.00000001)
        assert np.all(stats[m]['cap']['capture']>=0)
    for r in contrasts:
        if r['scenario']=='metrics':
            z=r['metric']
            left=next(s['value'] for s in perf if s['model']==r['left'] and s['method']=='recalibrated' and s['metric']==z)
            right=next(s['value'] for s in perf if s['model']==r['right'] and s['method']=='recalibrated' and s['metric']==z)
            equal(r['value'],left-right,'paired contrast')
    for rows in (perf,contrasts,capac,sens,curve_rows):
        for r in rows:
            assert r['valid_b']<=B and (not np.isfinite(r['lo']) or r['lo']<=r['hi'])
    assert all((FIG/(f'Fig{i}.png')).stat().st_size>2000 for i in [2,3,7,8,9])
    notes.append('B passed: group denominators, prediction sets, monotonic operating points, pairwise contrast signs, interval order, figure outputs.')
    digest=hashlib.sha256((PRIV/'pred.csv').read_bytes()).hexdigest()
    (PRIV/'evaluation_pass.json').write_text(json.dumps({'notes':notes,'pred_sha256':digest,
             'cohort_sha256':hashlib.sha256((PRIV/'cohort.csv').read_bytes()).hexdigest(),
             'B':B,'seed':RNGSEED},indent=2),encoding='utf8')
    print('\n'.join(notes))

def factor_levels(t):
    bins=lambda x,b,l:pd.cut(x,[-np.inf]+b+[np.inf],labels=l,right=False)
    def yesno(z):
        return z.map({1:'yes',0:'no'})
    # Categories are descriptive; explicit unknown groups retain the validation denominator.
    return {'Age':bins(t.age,[65],['<65','65+']),
            'Sex':t.male.map({1:'male',0:'female'}),
            'BMI':bins(t.bmi,[18.5,25,30],['<18.5','18.5-<25','25-<30','30+']),
            'Prior CKD code':yesno(t.ckd),'Early AKI':yesno(t.early),
            'Diabetes':yesno(t.dm),'Heart failure':yesno(t.hf),
            'Vasopressor':yesno(t.pressor),
            'SOFA':bins(t.sofa,[5,10],['<5','5-9','10+']),
            'ICU':t.unit.astype('string'),'Missing':(t.miss>.30).map({True:'>30%',False:'<=30%'}).where(t.miss.notna()),
            'Era':t.era.astype('string')}

def subset_defs(t):
    one=np.ones(len(t),dtype=bool)
    return {
        'S01':(one,t.y_first,'First SCr'),
        'S02':(one,t.y_min,'Minimum SCr'),
        'S03':(t.prior.eq(1),t.y,'Historical reference'),
        'S05':(t.early.eq(0),t.y,'No prior stage 1'),
        'S09':(t.miss.le(.30),t.y,'Missing <=30%'),
        'S11':(t.full.eq(1),t.y,'Complete follow-up'),
        'S16':(t.strict.eq(1),t.y,'Strict ascertainment'),
        'S17':(t.early.notna(),t.y,'Known early AKI status'),
        'S18':(t.esrd_dx.eq(0),t.y,'No discharge ESKD code'),
        'S19':(one,t.y_procedure,'Procedure-only KRT')}

def subrows(records,t,model,mask,y,meta,nrep,minclass):
    available=mask&np.isfinite(y)&np.isin(y,[0,1])
    obs=np.asarray(y)[available].astype(float)
    n=len(obs);k=int(obs.sum())
    common={**meta,'eligible':int(np.sum(mask)),'n':n,'events':k,'risk':k/n if n else np.nan}
    stats={}
    for m in M:
        score=model[m]['p'][available]
        row={**common,'model':m,'mean_prediction':score.mean() if n else np.nan}
        if min(k,n-k)<minclass:
            row['status']='descriptive_only'
        else:
            out=collect(obs,score,draws=nrep)[0]['metrics']
            stats[m]=out
            row['status']='evaluated'
            for name in ['auroc','ap','brier','oe','slope','citl']:
                ci=interval(out[name])
                row[name]=ci['value'];row[name+'_lo']=ci['lo'];row[name+'_hi']=ci['hi']
            equal(row['auroc'],roc_auc_score(obs,score),'subset AUC')
            equal(row['ap'],average_precision_score(obs,score),'subset AP')
            equal(row['brier'],np.square(obs-score).mean(),'subset Brier')
        records.append(row)
    if stats:
        for m in M:
            ci=interval(stats[m]['auroc']-stats['Static']['auroc'])
            r=records[-len(M)+M.index(m)]
            r['delta_static']=ci['value'];r['delta_lo']=ci['lo'];r['delta_hi']=ci['hi']

def forest(tab,fig_name,subset=False):
    grps=list(tab.groupby(['factor','level'],sort=False))
    if not grps:return
    labels=[(str(k[0])+' · '+str(k[1]))[:43]+'  ('+str(x.events.iloc[0])+'/'+str(x.n.iloc[0])+')' for k,x in grps]
    fig,(a,b)=canvas(w=11.8,h=max(4,.45*len(labels)+1.7))
    for j,((k,l),q) in enumerate(grps):
        for ax in (a,b):
            if j%2==0:ax.axhspan(j-.48,j+.48,color='#F1F6F8',lw=0)
        for i,m in enumerate(M):
            row=q[q.model==m].iloc[0]
            yy=j+(i-1.5)*.19
            for ax,stat in zip([a,b],['auroc','delta_static']):
                if stat=='delta_static' and m=='Static':continue
                low='delta_lo' if stat=='delta_static' else 'auroc_lo'
                high='delta_hi' if stat=='delta_static' else 'auroc_hi'
                ax.hlines(yy,row[low],row[high],color=C[i],lw=1.5)
                ax.scatter(row[stat],yy,s=12,color=C[i],zorder=3)
    for ax in [a,b]:
        ax.set_yticks(range(len(labels)),labels if ax==a else ['']*len(labels),fontsize=8.5)
        ax.set_ylim(len(labels)-.45,-.55)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    a.axvline(.5,ls=':',lw=1,color=INK)
    b.axvline(0,ls=':',lw=1,color=INK)
    panel(a,'A   Discrimination','AUROC (95% CI)')
    panel(b,'B   Paired differences','Δ AUROC versus static LGBM (95% CI)')
    handles=[Line2D([0],[0],color=C[i],lw=2,label=LAB[i]) for i in range(4)]
    a.legend(handles=handles,bbox_to_anchor=(0,1.085),loc='lower left',ncol=4,handlelength=1.4,columnspacing=.8)
    save(fig,fig_name)

def extra_analysis():
    check=json.loads((PRIV/'evaluation_pass.json').read_text(encoding='utf8'))
    for name in ('pred','cohort'):
        assert hashlib.sha256((PRIV/(name+'.csv')).read_bytes()).hexdigest()==check[name+'_sha256']
    ca,co,t,model=prepare()
    sub=[];sens=[]
    for f,vals in factor_levels(t).items():
        Z=vals.astype('string').fillna('Unknown')
        for l in sorted(Z.unique()):
            ix=(Z==l).to_numpy(bool)
            subrows(sub,t,model,ix,t.y.to_numpy(float),dict(factor=f,level=l),500,20)
    for key,(ix,Y,label) in subset_defs(t).items():
        subrows(sens,t,model,np.asarray(ix),np.asarray(Y,dtype=float),dict(factor=key,level=label),B,20)
    sub=pd.DataFrame(sub);sens=pd.DataFrame(sens)
    for k in ['auroc','auroc_lo','auroc_hi','brier','ap','citl','oe','slope','delta_static']:
        for d in (sub,sens):
            if k not in d:d[k]=np.nan
    csvout('subgroups',sub);csvout('sensitivity',sens)
    forest(sub[sub.status=='evaluated'],'eval_subgroups')
    forest(sens[sens.status=='evaluated'],'eval_frozen',True)
    notes=['A passed: available subset predictions cross-checked using sklearn AUROC, AP and direct Brier.']
    assert len(sub.factor.unique())==12 and len(sens)==10*4
    assert (sub.groupby(['factor','model']).n.sum()==len(t)).all()
    assert (sub.groupby(['factor','model']).events.sum()==t.y.sum()).all()
    for tab in [sub,sens]:
        assert tab.groupby(['factor','level']).size().eq(4).all()
        assert tab.groupby(['factor','level']).events.nunique().eq(1).all()
        assert tab.loc[tab.status!='evaluated','auroc'].isna().all()
        if (tab.status=='evaluated').any():
            x=tab[tab.status=='evaluated']
            assert (x.events>=20).all() and (x.n-x.events>=20).all()
            equal(x[x.model=='Static'].delta_static.to_numpy(),0.,'paired reference')
            assert x.auroc.between(0,1).all()
    notes.append('B passed: main input digest, subgroup partitions, patient/event totals, paired populations, small sample limits.')
    (PRIV/'evaluation_extra_pass.json').write_text(json.dumps({'notes':notes,'seed':RNGSEED},indent=2),encoding='utf8')
    print('\n'.join(notes))

def selftest():
    # Only analytic edge cases. No call to a database, no generated patient files.
    y=np.array([0,0,0,1,0,1,1,1.])
    p=np.array([.1,.3,.2,.3,.5,.6,.6,.5])
    w=np.array([[1]*8,[0,2,1,1,2,1,0,1],[1,1,1,2,0,1,1,1]],dtype=float)
    z=weighted_stats(y,p,w,np.array([.5,.3]))
    for i,sample in enumerate(w):
        ids=np.repeat(np.arange(len(y)),sample.astype(int))
        yy,pp=y[ids],p[ids]
        equal(z['metrics']['auroc'][i],roc_auc_score(yy,pp),'AUC ties')
        equal(z['metrics']['ap'][i],average_precision_score(yy,pp),'AP ties')
        for j,c in enumerate([.5,.3]):
            equal(z['sens']['tp'][i,j],yy[pp>=c].sum(),'threshold incl ties')
    assert np.isfinite(np.r_[z['cap']['capture'].ravel()]).all()
    equal(z['cap']['capture'][0,2],.5,'capacity ties')
    equal(z['cap']['capture'][0,3],.5,'capacity ties')
    equal(z['cap']['capture'][0,4],.625,'capacity ties')
    assert np.isinf(conformal_cut([.1,.2],.9))
    assert recal(y,np.full(len(y),.4))[2]=='offset'
    assert recal(y,1-p)[2]=='offset'
    z=collect(y,p,np.array([.5,.3]),draws=70)[0]
    d=collect(y,p,draws=70)[0]
    for k in d['metrics']:equal(z['metrics'][k],d['metrics'][k],'paired sampler')
    print('Edge-case checks passed')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=['main','extra','test'])
    task=parser.parse_args().stage
    if task=='test':selftest()
    else:
        for d in [FIG,OUT,PRIV]:d.mkdir(exist_ok=True)
        if task=='main':main_analysis()
        else:extra_analysis()
