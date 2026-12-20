"""Also compare the old 7-leaf fixed configuration M0F in new leave-unit-out and forward tests."""
from base36 import *
from sklearn.model_selection import StratifiedKFold
from estimate35 import calc
x=build()['WideExt'].to_numpy(float)
def score(i,j):
 def fit(a,b):
  fill=np.nanmedian(x[a],0);assert np.isfinite(fill).all()
  kw=trees.kw('reg');kw['num_threads']=1
  model=lgb.train(kw,lgb.Dataset(np.where(np.isfinite(x[a]),x[a],fill),label=y[a].astype(int)),num_boost_round=144)
  return model.predict(np.where(np.isfinite(x[b]),x[b],fill),num_threads=1)
 o=np.full(len(y),np.nan)
 for u,v in fold33.inner(i,y):
  assert not np.intersect1d(np.r_[u,v],j).size
  o[v]=fit(u,v)
 assert np.isnan(o[j]).all()
 return c.apply(c.fitted(i,o[i],'renal'),j,fit(i,j))
bank={};rows=[]
for k,i,j in ijobs+xjobs+[tjobs[0],tjobs[2]]:
 p=score(i,j)
 bank[k]=p
 rows.append(dict(panel=k,**ev.stats(y[j],p)))
for st,ii in [('unit',allidx),('cross',te)]:
 q=np.full(len(y),np.nan)
 for k,i,j in ijobs if st=='unit' else xjobs:q[j]=bank[k]
 bank[st+'_pool']=q[ii];rows.append(dict(panel=st+'_pool',**ev.stats(y[ii],q[ii])))
pt=hold('M0F','main')
assert abs(pt-np.load(A/'private/pred_late.npz')['Dyn_renal']).max()<1.e-8
p=pt[np.searchsorted(te,tjobs[1][2])]
bank['forward17']=p; rows.append(dict(panel='forward17',**ev.stats(y[tjobs[1][2]],p)))
df=save(rows,'original36')
np.savez(V/'original36.npz',**bank)
print(df[['panel','n','events','auc','ap','oe']].round(5).to_string(index=False))
ints=[]
s=np.load(V/'transport.npz')
for st,ii in [('unit',allidx),('cross',te)]:
 n=len(ii);rng=np.random.default_rng(36);res=[]
 for pos in range(0,2000,100):
  w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(100)],dtype=np.int16)
  if not pos:w=np.vstack([np.ones(n,dtype=np.int16),w])
  v=calc(w,y[ii],s[st+'_Direct'][ii],False);u=calc(w,y[ii],bank[st+'_pool'],False)
  res.append(np.column_stack([v[k]-u[k] for k in ['auc','ap','brier','oe']]))
 full=np.vstack(res)
 for k,r in zip(['auc','ap','brier','oe'],full.T):
  lo,hi=np.quantile(r[1:],[.025,.975])
  ints.append(dict(panel=st+'_pool',metric=k,estimate=r[0],lower=lo,upper=hi))
print(save(ints,'original36_ci').round(6).to_string(index=False))
