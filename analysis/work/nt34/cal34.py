from common34 import *
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score
z=pd.read_parquet(P/'renal.parquet')
assert np.array_equal(d.stay_id,z.stay_id) and np.array_equal(d.rid,z.rid)
N=P/'fit'
models=['Nine','Long','Perm','Standard','Dyn','Stat','WithTx','FullDyn']
variants=['raw','offset','logit','stage','renal']
renal=pd.DataFrame(dict(stage=z.visible1,unseen=z.no_pre,logbase=np.log(z.base.clip(.2,15)),logratio=np.log(z.ratio.clip(.25,5)),delta=z.change.clip(-2,3),delta_missing=z.change.isna().astype(float),delay=np.log1p(z.lag.clip(0,72)),freq=np.log1p(z.n48),hist=z.hist_source,first=z.first_source))
assert not np.isinf(renal.to_numpy()).any()
def save(df,tag):
 df=pd.DataFrame(df);assert not set(df)&set(['rid','stay_id','subject_id','hadm_id','intime','tm','charttime'])
 df.to_csv(S/(tag+'.csv'),index=False,encoding='utf-8-sig')
def path(k,name):
 if name=='Dyn':return N/f'tree_{k}_NoTxDynamic.npz'
 if name=='Stat':return oldP/f'tree_{k}_NoTxStatic.npz'
 if name=='WithTx':return oldP/'epochs'/f'{k}_Decay.npz'
 if name=='FullDyn':return oldP/f'tree_{k}_Dynamic.npz'
 return N/(k+'_'+name+'.npz')
def fillx(i,how):
 a=renal if how=='renal' else renal[['stage','unseen']]
 a=a.to_numpy(float);fill=np.nanmedian(a[i],axis=0)
 a=np.where(np.isfinite(a),a,fill);mu=a[i].mean(axis=0);sd=a[i].std(axis=0)
 # Keep binary effects on their original scale, standardize the five continuous terms
 sd[np.isin(np.arange(len(sd)),[0,1,5,8,9])]=1
 sd[sd<1.e-8]=1
 return (a-mu)/sd,fill,mu,sd
def solve(a,yy,pen,target):
 b=target.copy()
 for _ in range(60):
  e=expit(a@b)
  grad=a.T@(e-yy)+pen*(b-target)
  if max(abs(grad))<1.e-7:return b
  h=(a.T*(e*(1-e)))@a+np.diag(pen)
  step=np.linalg.solve(h,grad)
  b-=step/max(1.,max(abs(step))/2)
 raise ValueError('ridge fit')
def fitted(i,p,method):
 assert np.isfinite(p).all() and len(p)==len(i)
 if method=='raw':return np.empty((len(d),0)),np.array([0.,1.]),{}
 if method=='offset':
  a=brentq(lambda t:expit(ev.lg(p)+t).mean()-y[i].mean(),-35,35)
  return np.empty((len(d),0)),np.array([a,1.]),{}
 if method=='logit':return np.empty((len(d),0)),ev.line(y[i],p),{}
 r,fill,mu,sd=fillx(i,method)
 mat=np.column_stack([np.ones(len(i)),ev.lg(p),r[i]])
 target=np.zeros(mat.shape[1]);target[1]=1.
 pen=np.full_like(target,4.);pen[0]=0.;pen[1]=1.
 b=solve(mat,y[i],pen,target)
 return r,b,dict(fill=fill,mean=mu,scale=sd)
def apply(fit,ix,p):
 r,b,_=fit
 assert b[1]>0
 return expit(b[0]+b[1]*ev.lg(p)+r[ix]@b[2:])
def simple(i,j):
 a=renal.copy()
 for k in 'age male dm hf ht ckd cirrhosis bmi'.split():a[k]=d[k]
 x=a.to_numpy(float);x=np.where(np.isfinite(x),x,np.nanmedian(x[i],axis=0))
 x=(x-x[i].mean(0))/np.maximum(.01,x[i].std(0))
 x=np.column_stack([np.ones(len(x)),x])
 pen=np.full(x.shape[1],4.);pen[0]=0.
 b=solve(x[i],y[i],pen,np.zeros(len(pen)))
 return expit(x[i]@b),expit(x[j]@b)
def fold(k,i,j,ms):
 assert not np.intersect1d(i,j).size
 rows=[];pred={};timing=[];seeds=[]
 for name in ms:
  fpath=path(k,name)
  with np.load(fpath) as f:
   assert all(np.array_equal(f[a],b) for a,b in [('it',i),('iv',i),('io',j)])
   fit,po,pt=[f[t].astype(float) for t in ('fit','oof','pred')]
   if 'seedpred' in f:
    assert len(f['seeds'])==(10 if k=='main' else 3)
    assert np.allclose(pt,f['seedpred'].mean(0))
    timing.append(dict(job=k,model=name,epochs=int(f['chosen']),n_seeds=len(f['seeds'])))
   for meth in variants:
    m=fitted(i,po,meth)
    a=apply(m,i,fit);q=apply(m,j,pt)
    if k=='main':
     np.savez(P/f'map_{name}_{meth}.npz',b=m[1],**m[2])
     if 'seedpred' in f and meth in ['logit','renal']:
      for ss,v in zip(f['seeds'],f['seedpred']):
       seeds.append(dict(model=name,method=meth,seed=int(ss),**ev.stats(y[j],apply(m,j,v))))
    tag=name+'_'+meth;pred[tag]=q
    st=ev.stats(y[j],q);au=roc_auc_score(y[i],a)
    rows.append(dict(job=k,tag=tag,model=name,method=meth,fit_auc=au,gap=au-st['auc'],fit_brier=np.mean((a-y[i])**2),**st))
 a,q=simple(i,j);st=ev.stats(y[j],q);au=roc_auc_score(y[i],a)
 pred['Simple']=q;rows.append(dict(job=k,tag='Simple',model='Simple',method='ridge',fit_auc=au,gap=au-st['auc'],fit_brier=np.mean((a-y[i])**2),**st))
 return rows,pred,timing,seeds
def evaluate(part):
 sel={'late':'m','dev':'r','full':'u'}[part]
 rows=[];tts=[];pool={};ss=[]
 for key,i,j in jobs:
  if key[0]!=sel:continue
  res,pm,tt,seeds=fold(key,i,j,models)
  tts+=tt;rows+=res;ss+=seeds
  if key=='main':np.savez(P/'pred_late.npz',**pm)
  else:
   for tag,p in pm.items():
    ar=pool.setdefault(tag,np.full((3,len(d)),np.nan))
    assert np.isnan(ar[int(key[1]),j]).all()
    ar[int(key[1]),j]=p
 df=pd.DataFrame(rows)
 save(tts,'epochs_'+part);save(df,'metrics_'+part)
 if part=='late':
  save(ss,'seeds');print(df.query("model in ['Nine','Long','Stat','Dyn','Standard','Perm','Simple'] and method in ['logit','renal','ridge','stage']").filter(items="tag fit_auc auc gap ap brier oe slope predicted cap20".split()).round(5).to_string(index=False));return
 ii=tr if part=='dev' else allidx
 for ar in pool.values():
  assert np.isfinite(ar[:,ii]).all() and (part=='full' or np.isnan(ar[:,np.flatnonzero(d.era!='dev')]).all())
 np.savez(P/f'oof_{part}.npz',**{k:v[:,ii] for k,v in pool.items()})
 g=df.groupby('tag').agg(folds=('auc','size'),fit=('fit_auc','mean'),auc=('auc','mean'),sd=('auc','std'),gap=('gap','mean'),ap=('ap','mean'),brier=('brier','mean'),fit_brier=('fit_brier','mean'),oe=('oe','mean'),slope=('slope','mean'),intercept=('intercept','mean'),logloss=('logloss','mean'),cap20=('cap20','mean')).reset_index()
 save(g,'cv_'+part)
 print(g[g.tag.isin(['Nine_logit','Nine_renal','Long_logit','Long_renal','Dyn_logit','Dyn_renal','Stat_renal','Simple','Standard_renal','Perm_renal'])].round(5).to_string(index=False))
if __name__=='__main__':evaluate(sys.argv[1])
