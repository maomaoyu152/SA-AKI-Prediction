from base36 import *
from concurrent.futures import ThreadPoolExecutor
import subprocess
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
root=V/'fit'
orig={'Direct':'M3direct','LinearExt':'M3','WideExt':'M1'}
port={'Direct','LinearExt','WideExt','Renal12','NoCr','Basic41'}
def fit(x,i,j,ext=False,shuffle=0):
 # Accept training labels only. Feature transforms learned within folds.
 yy=y[i].copy()
 if shuffle:yy=np.random.default_rng(shuffle).permutation(yy)
 kw=trees.kw('small');kw.update(num_threads=1)
 assert (kw['num_leaves'],kw['max_depth'],kw['lambda_l2'],kw['min_data_in_leaf'])==(4,2,10,200)
 def learn(a,v):
  fill=np.nanmedian(x[i[a]],axis=0);assert np.isfinite(fill).all()
  z=np.where(np.isfinite(x[i[a]]),x[i[a]],fill)
  model=lgb.train(kw,lgb.Dataset(z,label=yy[a].astype(int)),num_boost_round=144)
  return model.predict(np.where(np.isfinite(x[v]),x[v],fill),num_threads=1),fill,model
 oof=np.full(len(i),np.nan)
 for a,b in StratifiedKFold(3,shuffle=True,random_state=7810).split(i,yy):
  assert not np.intersect1d(i[a],np.r_[i[b],j]).size and not np.any(np.isfinite(oof[b]))
  oof[b]=learn(a,i[b])[0]
 assert np.isfinite(oof).all()
 raw,fill,model=learn(np.arange(len(i)),j)
 if shuffle:return raw
 if ext:
  meta=c.fitted(i,oof,'renal');p=c.apply(meta,j,raw)
 else:
  b=ev.line(yy,oof);meta=(None,b,{})
  p=expit(b[0]+b[1]*logit(raw))
  assert b[1]>0
 return p,raw,oof,fill,model,meta
def load(tag,k):
 if tag in orig and (k.startswith('u') and not k.startswith('unit') or k=='main'):return hold(orig[tag],k)
 with np.load(root/tag/(k+'.npz')) as q:return q['p']
def execute(tag):
 x=build()[tag].to_numpy(float);path=root/tag;path.mkdir(parents=True,exist_ok=True)
 tt=time.time()
 for k,i,j in grid:
  if not (k=='main' or k.startswith('u') and not k.startswith('unit')):
   if tag not in port:continue
  elif tag in orig:continue
  p,raw,oof,fill,m,meta=fit(x,i,j,tag in ['LinearExt','WideExt'])
  if tag in port and k!='main' and (not k.startswith('u') or k.startswith('unit')):
   m.save_model(str(path/(k+'.txt')))
  replay=lgb.Booster(model_str=m.model_to_string()).predict(np.where(np.isfinite(x[j]),x[j],fill),num_threads=1)
  assert abs(replay-raw).max()<1.e-10
  np.savez(path/(k+'.npz'),p=p,raw=raw,fill=fill,i=i,j=j,b=meta[1],oof=oof,**{'stage2_'+kk:vv for kk,vv in meta[2].items()})
 print(tag,round(time.time()-tt,1),flush=True)
def nul():
 x=build()['Direct'].to_numpy(float)
 scores=[]
 for s in range(36001,36041):
  raw=fit(x,tr,te,shuffle=s)
  scores.append(dict(seed=s,auc=roc_auc_score(y[te],raw),ap=average_precision_score(y[te],raw)))
 ds=save(scores,'perm36')
 print('null',ds.auc.describe().to_dict())
def combine():
 res=[];store={}
 for t in build():
  for k,i,j in grid:
   if not (k=='main' or k.startswith('u') and not k.startswith('unit')) and t not in port:continue
   p=load(t,k)
   if t not in orig or k not in ['main']+[z[0] for z in fulljobs]:
    with np.load(root/t/(k+'.npz')) as z:
     assert np.array_equal(z['i'],i) and np.array_equal(z['j'],j)
     h=z['b'];q=expit(h[0]+h[1]*logit(z['raw']))
     if len(h)==2:assert abs(q-p).max()<1e-9
     else:assert abs(c.apply(c.fitted(i,z['oof'],'renal'),j,z['raw'])-p).max()<1e-9
   sm=ev.stats(y[j],p)
   ranks=rankdata(p);ne=sum(y[j]);assert abs((ranks@y[j]-ne*(ne+1)/2)/ne/(len(j)-ne)-sm['auc'])<1e-9
   res.append(dict(variant=t,split=k,**sm))
   for st in ['unit','cross']:
    if k.startswith(st+'_'):
     out=store.setdefault(st+'_'+t,np.full(len(d),np.nan))
     assert np.isnan(out[j]).all();out[j]=p
   if k=='main' and t in port:
    ii=tjobs[1][2];res.append(dict(variant=t,split='forward17',**ev.stats(y[ii],p[np.searchsorted(te,ii)])))
 for t in sorted(port):
  for part,ii in [('unit',allidx),('cross',te)]:
   arr=store[part+'_'+t];assert np.isfinite(arr).sum()==len(ii)
   res.append(dict(variant=t,split=part+'_pool',**ev.stats(y[ii],arr[ii])))
 np.savez(V/'transport.npz',**store)
 df=save(res,'details36')
 g=df[df.split.str.match('u[012]f')].groupby('variant')[['auc','ap','brier','oe','slope']].mean().join(df[df.split=='main'].set_index('variant')[['auc','ap','brier','oe','slope']],rsuffix='_late')
 assert (df[df.split.str.match('u[012]f')].groupby('variant').size()==15).all()
 print(save(g.reset_index(),'ablation36').round(4).to_string(index=False))
 v=df[~df.split.str.match('u[012]f')].pivot(index='split',columns='variant',values='auc')
 print(v[['Direct','LinearExt','Basic41','Renal12','NoCr']].round(4).to_string())
if __name__=='__main__':
 if len(sys.argv)==1 or sys.argv[1]=='continue36':
  names=list(build())+['null']
  if len(sys.argv)>1:names=[t for t in names if t not in ['Direct','Basic41','Triad','Renal12','NoCr','WideDirect']]
  def call(t):subprocess.run([sys.executable,'-B','-u',str(R/'fit36.py'),t],check=True)
  with ThreadPoolExecutor(5) as pool:list(pool.map(call,names))
  combine()
 elif sys.argv[1]=='null':nul()
 elif sys.argv[1]=='combine':combine()
 else:execute(sys.argv[1])
