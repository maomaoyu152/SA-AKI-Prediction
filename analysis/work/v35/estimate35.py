"""Fixed predictions, non-stratified patient-paired bootstrap, same weights across folds and models. No resampling of training."""
from core35 import *
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
from concurrent.futures import ThreadPoolExecutor
B=2000
def calibrated(w,y,p):
 x=logit(p);a=np.zeros(len(w));b=np.ones(len(w));o=a.copy()
 for _ in range(16):
  q=expit(a[:,None]+b[:,None]*x);v=w*(q*(1-q));e=w*(y-q)
  r=e.sum(1);s=e@x
  if max(abs(r).max(),abs(s).max())<1e-6:break
  g=v.sum(1);h=v@x;i=v@(x*x);det=g*i-h*h
  da=(r*i-s*h)/det;db=(s*g-r*h)/det
  damp=np.maximum(1.,np.maximum(abs(da),abs(db))/2)
  a+=da/damp;b+=db/damp
 else:raise ArithmeticError('slope')
 for _ in range(16):
  q=expit(x+o[:,None]);r=(w*(y-q)).sum(1)
  if abs(r).max()<1.e-6:break
  o+=np.clip(r/(w*(q*(1-q))).sum(1),-2,2)
 else:raise ArithmeticError('offset')
 return b,o
def calc(w,yy,p,main):
 idx=np.argsort(-p,kind='stable');end=np.r_[np.flatnonzero(np.diff(p[idx])!=0),len(idx)-1]
 a=w[:,idx].astype(float);yp=yy[idx]
 tp=np.cumsum(a*yp,axis=1)[:,end];ct=np.cumsum(a,axis=1)[:,end]
 nt=ct[:,-1];ne=tp[:,-1]; assert ((ne>0)&(ne<nt)).all()
 prev=np.column_stack([np.zeros(len(a)),tp[:,:-1]])
 fp=ct-tp;dn=fp-np.column_stack([np.zeros(len(a)),fp[:,:-1]])
 auc=np.sum(.5*dn*(tp+prev),axis=1)/(ne*(nt-ne))
 ap=np.sum(tp/np.maximum(ct,1)*(tp-prev),1)/ne
 f=p[idx];yy2=yy[idx]
 out=dict(auc=auc,ap=ap,brier=(a@((f-yy2)**2))/nt,oe=ne/(a@f),logloss=(a@np.where(yy2,-np.log(f),-np.log1p(-f)))/nt)
 if main:out['slope'],out['intercept']=calibrated(a,yp,f)
 return out
def run(sample):
 full=sample=='full';pr=pred(sample);ix=allidx if full else te;Y=y[ix];n=len(ix)
 rng=np.random.default_rng(201218+int(full))
 ws=np.empty((B+1,n),dtype=np.int16);ws[0]=1
 for k in range(1,B+1):ws[k]=np.bincount(rng.integers(n,size=n),minlength=n)
 folds=[(k,int(k[1]),j) for k,i,j in fulljobs] if full else [('main',0,np.arange(n))]
 df=pd.read_csv(A/f'tables/metrics_{sample}.csv').set_index(['job','tag'])
 def work(tag):
  res={};ft=[];detail=[]
  for k,r,j in folds:
   pp=pr[tag][r,j];yy=Y[j];row=df.loc[(k,tag)]
   st=ev.stats(yy,pp);detail.append(dict(tag=tag,job=k,fit=row.fit_auc,gap=row.fit_auc-st['auc'],**st))
   for key in ['auc','brier','ap','oe','slope','intercept','logloss']:
    assert abs(st[key]-row[key])<1e-8
   for s in range(0,B+1,96):
    w=ws[s:s+96,j];r1=calc(w,yy,pp,tag in tags[:2])
    for name,arr in r1.items():
     if s==0:assert abs(arr[0]-st[name])<1.e-6,(tag,name,arr[0],st[name])
     res.setdefault(name,np.zeros(B+1))[s:s+len(w)]+=arr/len(folds)
  print('checked',sample,tag,flush=True)
  return tag,res,detail
 with ThreadPoolExecutor(4) as pool:data=list(pool.map(work,tags))
 means={t:v for t,v,_ in data}
 dt=save([row for _,_,r in data for row in r],f's2_folds_{sample}')
 ci=[]
 def one(t,ref,m,v):
  assert np.isfinite(v).all()
  lo,hi=np.percentile(v[1:],[2.5,97.5])
  ci.append(dict(sample=sample,left=t,right=ref,metric=m,estimate=v[0],lower=lo,upper=hi,reps=B))
 for t,v in means.items():
  for m,u in v.items():one(t,'none',m,u)
 pairs=[('Nine_renal','Dyn_renal'),('Nine_renal','Standard_renal'),('Nine_renal','Perm_renal'),('Nine_renal','Nine_logit'),('Dyn_renal','Stat_renal'),('Dyn_renal','Simple'),('Dyn_renal','Dyn_logit')]
 for t,b in pairs:
  for m in means[t].keys()&means[b].keys():one(t,b,m,means[t][m]-means[b][m])
 save(ci,f's2_ci_{sample}')
 final=[]
 for t in tags:
  sub=dt[dt.tag==t]
  g={col:sub[col].mean() for col in 'fit auc gap ap brier logloss oe intercept slope'.split()}
  for m,v in means[t].items():assert abs(g[m]-v[0])<1e-6
  final.append(dict(sample=sample,tag=t,n=n,events=Y.sum(),auc_fold_sd=sub.auc.std() if full else np.nan,**g))
 print(save(final,f's2_summary_{sample}').round(5).to_string(index=False))
if __name__=='__main__':
 run('full');run('late')
