"""Integrated gradients for the fixed temporal GRU ensemble using all held-out patients."""
from pathlib import Path
import sys,subprocess
if __name__=='__main__' and len(sys.argv)==1:
 from concurrent.futures import ThreadPoolExecutor
 def worker(k):
  subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),str(k)],check=True)
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(worker,range(4)))
 worker('combine');sys.exit(0)
from netplus import *
from scipy.special import logit
def evaluate(k):
 tic=perf_counter()
 pack,_=transform(tr)
 models=[load(pack,E/'main_Nine'/f'{s}_9.npz').requires_grad_(False) for s in m.SEEDS]
 with np.load(E/'main_Nine.npz') as d0:
  r,b,_=c.fitted(tr,d0['oof'],'renal')
  assert np.array_equal(d0['it'],tr) and np.array_equal(d0['io'],te)
 def logits(x,s):
  p=torch.stack([net(x,s).double().sigmoid() for net in models]).mean(0)
  return torch.logit(p)*b[1]
 def explain(i,nodes):
  a,s=[t[i] for t in pack]
  ref=torch.zeros_like(a);ref[:,:,58:87]=torch.arange(1,7)[None,:,None]/6
  xr=torch.zeros_like(s)
  delta=a-ref
  v=np.polynomial.legendre.leggauss(nodes)
  alphas=((v[0]+1.)/2.).reshape(-1,1,1)
  weights=(v[1]/2.).reshape(-1,1,1)
  grad=torch.zeros_like(a,dtype=torch.float64)
  stat=torch.zeros_like(s,dtype=torch.float64)
  for hh in range(0,nodes,16):
   a0=torch.tensor(alphas[hh:hh+16],dtype=torch.float32)
   w0=torch.tensor(weights[hh:hh+16],dtype=torch.float64)
   seq=(ref+(a0[...,None]*delta)).reshape(-1,6,116).requires_grad_(True)
   tab=(xr+a0*s).reshape(-1,8).requires_grad_(True)
   out=logits(seq,tab)
   ga,gb=torch.autograd.grad(out.sum(),(seq,tab))
   grad+=(ga.view(-1,len(i),6,116)*w0[...,None]).sum(0)
   stat+=(gb.view(-1,len(i),8)*w0).sum(0)
  dx=(grad*delta).numpy();ds=(stat*s).numpy()
  r0=logits(ref,xr).numpy();r1=logits(a,s).numpy()
  loss=r1-r0-dx.sum((1,2))-ds.sum(1)
  return dx,ds,r0,r1,loss
 ids=np.array_split(te,4)[k];out=[]
 for j in range(0,len(ids),72):
  i=ids[j:j+72]
  dx,ds,r0,r1,loss=explain(i,64);initial=loss.copy()
  for n in [256,768]:
   q=abs(loss)>.02
   if not q.any():break
   dx[q],ds[q],r0[q],r1[q],loss[q]=explain(i[q],n)
  out.append((dx,ds,r0,r1,loss,initial))
 dx,ds,r0,r1,loss,initial=[np.concatenate(a) for a in zip(*out)]
 ex=r[ids]*b[2:];actual=expit(r1+b[0]+ex.sum(1))
 with np.load(W/'nt34/private/pred_late.npz') as src:err=abs(actual-src['Nine_renal'][np.searchsorted(te,ids)])
 assert err.max()<5e-6
 np.savez(V/f'netplus_ig{k}.npz',ids=ids,dx=dx,ds=ds,r0=r0,r1=r1,resid=loss,initial=initial,ex=ex,err=err)
 print('part',k,len(ids),abs(loss).max(),abs(loss).mean(),round(perf_counter()-tic,1),flush=True)
def combine():
 q=[]
 for k in range(4):
  with np.load(V/f'netplus_ig{k}.npz') as src:q.append(dict(src))
 def vec(n):return np.concatenate([r[n] for r in q])
 assert np.array_equal(vec('ids'),te)
 dx=vec('dx').reshape(len(te),6,4,29);ds=vec('ds');ex=vec('ex')
 absres=abs(vec('r1')-vec('r0')-dx.sum((1,2,3))-ds.sum(1))
 assert max(abs(absres-abs(vec('resid'))))<1e-10 and np.isfinite(dx).all()
 with np.load(W/'nt34/private/map_Nine_renal.npz') as mm,np.load(W/'nt34/private/pred_late.npz') as src:
  base=mm['b'][0]+vec('r0');truth=src['Nine_renal']
  replay=expit(base+ex.sum(1)+ds.sum(1)+dx.sum((1,2,3)))
  diff=abs(replay-truth)
 assert np.ptp(base)<2.e-5
 rec=[];g=[]
 for h in range(6):
  for j,f in enumerate(names):
   a=dx[:,h,:,j]
   val,msk,delta,cnt=abs(a).mean(0)
   rec.append(dict(feature=f,hour=h+1,n=len(te),abs_ig=abs(a).sum(1).mean(),signed_ig=a.sum(1).mean(),net_abs=abs(a.sum(1)).mean(),value=val,mask=msk,elapsed=delta,count=cnt))
 for role,tag,matrix in [('static',m.STATIC,ds),('renal',list(c.renal),ex)]:
  for j,f in enumerate(tag):
   a=matrix[:,j]
   g.append(dict(feature=f,role=role,n=len(te),abs_ig=abs(a).mean(),signed_ig=a.mean()))
 t=table(rec,'ig')
 u=table(g,'ig_context')
 assert np.allclose(t[['value','mask','elapsed','count']].sum(1),t.abs_ig) and len(t)==174 and len(u)==18
 assert abs(t.abs_ig.sum()-abs(dx).sum((1,2,3)).mean())<1e-9
 assert np.max(abs(absres))<.06 and np.mean(absres)<.008 and diff.mean()<.001
 print(table([dict(n=len(te),seeds=10,nodes_initial=64,refined=sum(abs(vec('initial'))>.02),reference=base.mean(),logit_error_mean=absres.mean(),logit_error_p95=np.quantile(absres,.95),logit_error_max=absres.max(),prob_error_mean=diff.mean(),prob_error_max=diff.max(),network_replay_max=vec('err').max(),full_abs_ig=t.abs_ig.sum()+u.abs_ig.sum())],'ig_check').to_string(index=False))
 print(t.groupby('hour').abs_ig.sum())
 print(t.groupby('feature').abs_ig.sum().sort_values(ascending=False).head(5))
if __name__=='__main__':
 if sys.argv[1]=='combine':combine()
 else:evaluate(int(sys.argv[1]))
