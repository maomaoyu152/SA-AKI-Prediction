from fold33 import *
from scipy.special import expit,logit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import warnings
def lg(p):return logit(np.clip(p,1.e-10,1-1.e-10))
def line(y,p):
 l=lg(p)
 x=np.column_stack([np.ones(len(y)),l]);b=np.array([0.,1.])
 for i in range(50):
  q=expit(x@b);r=x.T@(q-y)
  if np.max(abs(r))<1.e-8:return b
  step=np.linalg.solve((x.T*(q*(1-q)))@x,r)
  if np.max(abs(step))>2:step*=2./np.max(abs(step))
  b-=step
 raise ValueError('calibration not converged')
def calibrate(b,p):return expit(b[0]+b[1]*lg(p))
def cap(y,p,r=.2):
 n=int(np.ceil(len(p)*r));v=np.sort(p)[-n]
 tp=y[p>v].sum()+y[p==v].sum()*(n-sum(p>v))/sum(p==v)
 return tp/y.sum(),tp/n,n
def stats(y,p):
 assert len(p)==len(y) and np.isfinite(p).all() and np.isfinite(y).all() and p.min()>0 and p.max()<1
 l=lg(p);a,b=line(y,p);hit,ppv,n=cap(y,p)
 return dict(n=len(y),events=int(sum(y)),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=np.mean((y-p)**2),logloss=np.mean(np.logaddexp(0,l)-y*l),oe=sum(y)/sum(p),observed=np.mean(y),predicted=np.mean(p),intercept=brentq(lambda x:expit(x+l).mean()-y.mean(),-40,40),joint_intercept=a,slope=b,cap20=hit,ppv20=ppv,review=n)
def get(k):
 for prefix in ['tree','net']:
  for path in sorted(P.glob(f'{prefix}_{k}_*.npz')):yield path.stem.split('_')[-1],path
 if k!='wide':
  for name in ['Flat','FlatPlus']:yield name,P/'extra'/f'{k}_{name}.npz'
  if k=='main' or k.startswith('r0'):
   for path in sorted((P/'epochs').glob(k+'_*.npz')):yield 'Long'+path.stem.split('_')[-1],path
def effects(y,p,t):
 h=p>=t;tp=sum(y[h]);fp=sum(h)-tp;n=len(y);pos=sum(y);fn=pos-tp;tn=n-pos-fp
 return dict(threshold=t,alerts=h.mean(),true=tp/n,false=fp/n,missed=fn/n,sens=tp/pos,spec=tn/(n-pos),ppv=tp/sum(h) if sum(h) else np.nan,npv=tn/sum(~h) if sum(~h) else np.nan,nne=sum(h)/tp if tp else np.nan,nb=(tp-fp*t/(1-t))/n,all_nb=(pos-(n-pos)*t/(1-t))/n)
def execute():
 d=load();y=d.y.values
 results=[];cal=[];rep={};seeds=[];cb=[];risk=[];work=[];caps=[];decision=[];early=[];subgroup=[];summary=[];params=[]
 for k,i,j in jobs(d):
  yy=y[j]
  for name,path in get(k):
   with np.load(path) as data:
    it,iv,io,p,x,fit=[data[n] for n in ['it','iv','io','pred','oof','fit']]
    assert np.array_equal(io,j) and not np.intersect1d(np.r_[it,iv],j).size and np.isin(np.r_[it,iv],i).all()
    b=line(y[iv],x);assert b[1]>0
    params.append(dict(job=k,model=name,cal_n=len(iv),cal_e=sum(y[iv]),alpha=b[0],beta=b[1]))
    c=calibrate(b,p);o=calibrate(b,x)
    if 'seedpred' in data:
     for ss,pp in zip(data['seeds'],data['seedpred']):seeds.append(dict(job=k,model=name,seed=ss,**stats(yy,pp)))
    train=roc_auc_score(y[it],fit)
    for ver,pred in [('raw',p),('cal',c)]:
     sm=stats(yy,pred)
     results.append(dict(job=k,model=name,version=ver,fit_auc=train,gap=train-sm['auc'],**sm))
     if k.startswith('r'):
      rep.setdefault((name,k[:2],ver),np.full(len(y),np.nan))[j]=pred
     else:
      for t in np.arange(1,31)/100:decision.append(dict(job=k,model=name,version=ver,**effects(yy,pred,t)))
      for f,g in enumerate(np.array_split(np.argsort(pred,kind='stable'),10)):
       risk.append(dict(job=k,model=name,version=ver,decile=f+1,n=len(g),e=sum(yy[g]),pred=pred[g].mean(),obs=yy[g].mean(),min_p=pred[g].min(),max_p=pred[g].max()))
    if k.startswith('r'):continue
    cb.append((k+'_'+name,sm['observed']*len(j),sum(yy),0,1))
    for r in [.05,.10,.20,.30,.40,.50]:
     frac,ppv,n=cap(yy,c,r)
     caps.append(dict(job=k,model=name,capacity=r,n=n,hit=frac,ppv=ppv,lift=frac/(n/len(j)),nne=1/ppv))
    for sen in [.80,.85,.90,.95]:
     t=np.sort(o[y[iv]==1])[-int(np.ceil(sen*sum(y[iv])))]
     work.append(dict(job=k,model=name,target=sen,**effects(yy,c,t)))
    if k=='main':
     h=d.iloc[j]
     for reason,v in [('enough_kinetics',h.pair7|h.krt|h.death24),('sufficient',~h.obs.eq('O3')),('no_end_dx',~h.end_dx),('early0',h.early==0),('high0',~h.high),('C1',h.miss30<=9),('era2017_19',h.hi<2020),('era2020_22',h.lo>=2020)]:
      subgroup.append(dict(model=name,sub=reason,**stats(yy[v],c[v])))
  print(k,flush=True)
 save(params,'s7_params')
 a=save(results,'s7_metrics')
 b=save(seeds,'s7_seed')
 save(b[b.job.isin(['main','wide'])].groupby(['job','model']).agg(seeds=('seed','size'),avg=('auc','mean'),sd=('auc','std'),low=('auc','min'),high=('auc','max'),avg_ap=('ap','mean'),avg_brier=('brier','mean')).reset_index(),'s7_spread')
 for (m,r,ver),p in rep.items():
  ok=np.isfinite(p);assert ok.sum()==3454
  early.append(dict(model=m,rep=r,version=ver,**stats(y[ok],p[ok])))
 save(early,'s7_pooled')
 v=a[a.job.str.startswith('r')].groupby(['version','model']).agg(folds=('job','size'),fit=('fit_auc','mean'),auc=('auc','mean'),sd=('auc','std'),ap=('ap','mean'),gap=('gap','mean'),brier=('brier','mean'),slope=('slope','mean'),oe=('oe','mean'),cap20=('cap20','mean')).reset_index()
 save(v,'s7_cv')
 print(v[v.version=='raw'].round(4).to_string(index=False))
 print(a[(a.job=='main')&(a.version=='cal')][['model','auc','ap','brier','oe','intercept','slope','cap20']].round(4).to_string(index=False))
 for lab,x in [('clinical',work),('capacity',caps),('dca',decision),('decile',risk),('sub',subgroup)]:save(x,'s7_'+lab)
 s=b[(b.seed==3101)&b.job.str.startswith('r0')].groupby('model')[['auc','ap','brier','slope']].mean().reset_index()
 save(s,'s7_length')
 check('metrics',cb,['eval33.py']+['tables/s7_'+n+'.csv' for n in 'params metrics seed spread pooled cv clinical capacity dca decile sub length'.split()],43)
if __name__=='__main__':
 with threadpool_limits(limits=1):execute()
