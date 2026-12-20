from base33 import *
from fold33 import load,inner,jobs,four
from types import SimpleNamespace
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.special import expit
sys.path.insert(0,'v32')
import networks as nw
torch=nw.torch;m=nw.m;torch.set_num_threads(1)
N=P/'net';N.mkdir(exist_ok=True)
kinds={'GRU':'standard','Decay':'decay','Fusion':'fusion','Shuffle':'shuffle','MLP':'mlp','NoTxGRU':'standard','FourG':'standard'}
def setup():
 global z
 d=load()
 with np.load(P/'seq.npz') as t:
  assert np.array_equal(t['rid'],d.rid)
  z=SimpleNamespace(n=len(d),s=d[m.STATIC].to_numpy('f'),x=t['x'],counts=t['counts'].astype('f'),first=t['first'],names=t['names'].tolist(),y=d.y.to_numpy(float))
def design(z,it,kind,seed,tx):
 keep=nw.columns(z,tx);x=z.x[:,:,keep];c=z.counts[:,:,keep]
 if kind=='shuffle':
  idx=np.arange(len(x))[:,None];order=np.random.default_rng(18000+seed).random((len(x),6)).argsort(1)
  x=x[idx,order];c=c[idx,order]
  assert np.array_equal(c.sum(1),z.counts[:,:,keep].sum(1))
 s=np.column_stack([z.s,z.first[:,keep]]) if kind in ['fusion','mlp','shuffle'] else z.s
 a,b,t=m.inputs(x,c,s,it)
 return (a,b),t
def fitnet(y,pack,kind,it,seed,steps,v=None,pre=None):
 torch.manual_seed(seed);net=nw.factory(pack,kind)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
 a,s=pack[0][it],pack[1][it];lab=torch.tensor(y[it],dtype=torch.float32)
 assert torch.isfinite(lab).all() and torch.isfinite(a).all() and torch.isfinite(s).all()
 h=[];p=[];step=0;total=0.;n=0
 while step<max(steps):
  for b in torch.randperm(len(it)).split(128):
   net.train();opt.zero_grad(set_to_none=True)
   loss=torch.nn.functional.binary_cross_entropy_with_logits(net(a[b],s[b]),lab[b])
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   total+=float(loss.detach())*len(b);n+=len(b);step+=1
   if step%32==0:
    row=dict(step=step,batchloss=total/n)
    if v is not None:
     l=m.logits(net,pack[0][v],pack[1][v]).astype(float)
     row.update(vloss=np.mean(np.logaddexp(0,l)-y[v]*l),vauc=nw.roc_auc_score(y[v],l))
     if step in steps:p.append(expit(l))
    h.append(row);total=0.;n=0
   if step==max(steps):break
 return net.eval(),h,p
def work(job):
 key,i,j,model=job;start=perf_counter()
 path=N/(key+'_'+model);path.mkdir(exist_ok=True)
 dest=P/f'net_{key}_{model}.npz'
 if dest.exists() and (path/'trace.csv').exists():return key,model,'cached'
 y=np.full(len(z.y),np.nan);y[i]=z.y[i];kind=kinds[model]
 tx='no_tx' if model.startswith('NoTx') else 'full';seeds=m.SEEDS[:10 if key=='main' else 3]
 traces=[];out=[];fit=[];validation=[];select=[];nseed=len(seeds)
 if model=='FourG':
  it,tune,iv,conf=four(i,y)
 else:
  it=i;iv=i
  steps=[96,160,224];oo=np.full((3,len(y)),np.nan)
  for f,(a,b) in enumerate(inner(i,y)):
   pack,_=design(z,a,kind,3101,tx)
   net,h,p=fitnet(y,pack,kind,a,3101,steps,v=b)
   traces.extend([dict(part='inner'+str(f),seed=3101,**t) for t in h])
   oo[:,b]=np.asarray(p)
  assert np.isfinite(oo[:,i]).all() and np.isnan(oo[:,j]).all()
  losses=-np.mean(y[i]*np.log(oo[:,i])+(1-y[i])*np.log1p(-oo[:,i]),axis=1)
  best=np.argmin(losses);chosen=steps[best];validation=oo[best,i]
  assert np.isfinite(losses).all()
  np.savez(path/'internal.npz',pred=oo[:,i],losses=losses,steps=steps,chosen=chosen)
 for seed in seeds:
  pack,trans=design(z,it,kind,seed,tx)
  if seed==3101:np.savez(path/'scale.npz',**trans)
  if model=='FourG':
   net,info,h,_=nw.train(SimpleNamespace(y=y),pack,it,tune,seed,'u128slow',kind,factory=nw.factory)
   chosen=info['step'];validation.append(nw.evalat(net,pack,iv))
  else:net,h,_=fitnet(y,pack,kind,it,seed,[chosen])
  select.append(chosen)
  traces.extend([dict(part='fit',seed=seed,**t) for t in h])
  file=path/f'{seed}.npz';nw.savenet(net,file)
  p=nw.evalat(net,pack,j)
  assert np.array_equal(p,nw.evalat(nw.reloadnet(nw.factory(pack,kind),file),pack,j))
  out.append(p);fit.append(nw.evalat(net,pack,it))
 if model=='FourG':validation=np.mean(validation,0)
 elapsed=perf_counter()-start
 np.savez(dest,it=it,iv=iv,io=j,fit=np.mean(fit,0),oof=validation,pred=np.mean(out,0),seedpred=out,steps=select,seeds=seeds,parameters=sum(x.numel() for x in net.parameters()),seconds=elapsed)
 pd.DataFrame(traces).to_csv(path/'trace.csv',index=False)
 return key,model,round(elapsed,1)
def args():
 d=load()
 return [(k,i,j,m) for k,i,j in jobs(d) for m in kinds if k!='wide' or m in ('GRU','Fusion','Decay')]
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3,initializer=setup) as ex:
  fs=[ex.submit(work,u) for u in args()]
  for x in as_completed(fs):print(*x.result(),flush=True)
