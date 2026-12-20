"""9-epoch GRU. Run python -B plus36/netplus.py. Nothing patient-level leaves private/."""
from pathlib import Path
import sys,os,subprocess
home=Path(__file__).resolve().parent
TARGETS=['H','H0','V0','CP']
if __name__=='__main__' and len(sys.argv)==1:
 from concurrent.futures import ThreadPoolExecutor
 def worker(t):
  subprocess.run([sys.executable,'-B','-X','utf8',str(home/'netplus.py'),t],cwd=home,check=True)
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(worker,TARGETS))
 sys.exit(0)
from gate import R,W,co,c,d,y,tr,te,np,pd,masks
import models as m
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from time import perf_counter
torch.set_num_threads(1)
V=R/'private';S=R/'tables';E=W/'nt34/private/fit'
for f in (V,S):f.mkdir(exist_ok=True,parents=True)
def table(a,name):
 t=pd.DataFrame(a)
 assert len(t) and not set('subject_id hadm_id intime rid stay_id'.split()) & set(t.columns)
 t.to_csv(S/f'netplus_{name}.csv',index=False,encoding='utf-8-sig')
 return t
def indices(k):
 if k=='main':return tr,te
 if k=='CP':
  i,o=train_test_split(tr,test_size=.2,random_state=3641,stratify=y[tr])
  return i,np.r_[o,te]
 msk=masks()[k];return tr[msk[tr]],te[msk[te]]
with np.load(c.oldP/'seq.npz') as r:
 assert np.array_equal(r['rid'],d.rid)
 keep=[i for i,k in enumerate(r['names']) if not k.startswith('m_')]
 names=r['names'][keep].tolist()
 x=r['x'][:,:,keep][:,:,list(range(29))]
 cnt=r['counts'].astype('f')[:,:,keep][:,:,list(range(29))]
sta=d[m.STATIC].to_numpy('f')
assert x.shape==cnt.shape==(8640,6,29) and sta.shape==(8640,8)
assert np.array_equal(np.isfinite(x),cnt>0)
def transform(i):
 a,s,prep=m.inputs(x,cnt,sta,i)
 assert torch.isfinite(a).all() and torch.isfinite(s).all()
 return (a,s),prep
def predict(net,pack,ix):
 return expit(m.logits(net,pack[0][ix],pack[1][ix]).astype(float))
def load(pack,path):
 net=m.make_model(*pack,True)
 with np.load(path) as w:net.load_state_dict({k:torch.from_numpy(w[k]) for k in w})
 return net.eval()
def fit(pack,a,b,seed,label,save=None,curve=None):
 torch.manual_seed(seed)
 net=m.make_model(*pack,True)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
 xx,ss=pack[0][a],pack[1][a]
 yy=torch.tensor(label[a],dtype=torch.float32)
 assert torch.isfinite(yy).all()
 for ep in range(1,10):
  for j in torch.randperm(len(a)).split(128):
   net.train();opt.zero_grad(set_to_none=True)
   loss=torch.nn.functional.binary_cross_entropy_with_logits(net(xx[j],ss[j]),yy[j])
   loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),5)
   opt.step()
  if curve is not None:
   r=dict(epoch=ep)
   for part,idx in [('train',a),('valid',b)]:
    logits=m.logits(net,pack[0][idx],pack[1][idx]).astype(float)
    r[part+'_loss']=np.mean(np.logaddexp(0,logits)-label[idx]*logits)
    r[part+'_auc']=roc_auc_score(label[idx],logits)
   curve.append(r)
 out=predict(net,pack,b)
 if save is not None:
  np.savez(save,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
  assert np.array_equal(out,predict(load(pack,save),pack,b))
 return predict(net,pack,a),out
def run(k):
 tic=perf_counter();i,j=indices(k)
 assert not set(co.subject_id.iloc[i]) & set(co.subject_id.iloc[j])
 path=V/('netplus_'+k);path.mkdir(exist_ok=True)
 label=np.full(len(d),np.nan);label[i]=y[i]
 raw=np.full(len(d),np.nan)
 for f,(a,b) in enumerate(c.fold33.inner(i,label)):
  assert np.isnan(raw[b]).all() and not np.intersect1d(a,np.r_[b,j]).size
  pack,prep=transform(a)
  np.savez(path/f'inner_scale_{f}.npz',**prep,it=a,io=b)
  _,raw[b]=fit(pack,a,b,3101,label,path/f'inner_{f}.npz')
 assert np.isnan(raw[j]).all() and np.isfinite(raw[i]).all()
 meta=c.fitted(i,raw[i],'renal')
 pack,prep=transform(i)
 np.savez(path/'scale.npz',**prep)
 net_fit=[];net_out=[]
 for seed in m.SEEDS:
  a,b=fit(pack,i,j,seed,label,path/f'{seed}.npz')
  net_fit.append(a);net_out.append(b)
 fitp=c.apply(meta,i,np.mean(net_fit,0))
 p=c.apply(meta,j,np.mean(net_out,0))
 assert np.all(np.isfinite(p)) and np.all((p>0)&(p<1))
 save=V/f'netplus_{k}.npz'
 np.savez(save.with_suffix('.part.npz'),it=i,io=j,fit=fitp,pred=p,seeds=m.SEEDS,seedpred=net_out,oof=raw[i],raw=np.mean(net_out,0),b=meta[1],**meta[2])
 save.with_suffix('.part.npz').replace(save)
 print('GRU',k,len(i),len(j),len(net_out),round(perf_counter()-tic,1),'seconds',flush=True)
if __name__=='__main__':
 assert sys.argv[1] in TARGETS
 run(sys.argv[1])
