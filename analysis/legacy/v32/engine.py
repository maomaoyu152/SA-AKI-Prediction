from pathlib import Path
import os,sys
sys.path.insert(0,'v31')
from core import data, m, ev, stats, np, pd, logit, expit
from verify import R,P,S,Q,save
import torch
from torch import nn
import copy,math
from sklearn.metrics import roc_auc_score,average_precision_score
torch.set_num_threads(1)
POL={'epoch':(256,.003),'u32':(32,.003),'u64':(64,.003),'u128':(128,.003),'u256':(256,.003),'u128slow':(128,.001),'u128low':(128,.0005)}
def prepare(z,it,keep=None):
 x,c=z.x,z.counts
 if keep is not None:x,c=x[:,:,keep],c[:,:,keep]
 a,s,_=m.inputs(x,c,z.s,it)
 return a,s
def standard(pack):
 return m.make_model(*pack)
def train(z,pack,it,iv,seed,policy,kind='standard',extra=False,factory=None):
 a,s=pack
 torch.manual_seed(seed)
 if factory is None:net=standard(pack)
 else:net=factory(pack,kind)
 bs,lr=POL[policy];is_epoch=policy=='epoch'
 assert len(np.intersect1d(it,iv))==0
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
 y=torch.tensor(z.y[it],dtype=torch.float32)
 assert torch.isfinite(y).all() and np.isfinite(z.y[iv]).all()
 ai=a[it];si=s[it];av=a[iv];sv=s[iv];yv=z.y[iv]
 hist=[];best=float('inf');chosen=0;stop=0;net160=None
 per=math.ceil(len(it)/bs);every=per if is_epoch else 8
 limit=per*40 if is_epoch else 320
 minstep=per if is_epoch else 64
 patience=per*6 if is_epoch else 64
 step=0;loss_sum=0;nb=0
 while step<limit or (extra and step<160):
  for batch in torch.randperm(len(it)).split(bs):
   net.train()
   opt.zero_grad(set_to_none=True)
   b=net(ai[batch],si[batch])
   loss=nn.functional.binary_cross_entropy_with_logits(b,y[batch])
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   step+=1;loss_sum+=float(loss.detach())*len(batch);nb+=len(batch)
   if extra and step==160:net160=copy.deepcopy(net).eval()
   if step%every==0 or (extra and step==160):
    v=m.logits(net,av,sv).astype(float)
    vl=np.mean(np.logaddexp(0.,v)-yv*v)
    auc=roc_auc_score(yv,v)
    hist.append(dict(step=step,fit_batch_loss=loss_sum/nb,tune_loss=vl,tune_auc=auc,active=int(not stop and step%every==0)))
    loss_sum=0;nb=0
    if not stop and step%every==0:
     if step>=minstep and vl<best-1e-6:
      best=vl;chosen=step;weights=copy.deepcopy(net.state_dict())
     if (chosen and step-chosen>=patience) or step>=limit:stop=step
   if stop and (not extra or step>=160):break
  if stop and (not extra or step>=160):break
 assert chosen and stop and chosen<=stop<=limit
 net.load_state_dict(weights);net.eval()
 chk=m.logits(net,av,sv).astype(float)
 assert abs(np.mean(np.logaddexp(0.,chk)-yv*chk)-best)<1e-9
 return net,dict(step=chosen,stop=stop,batch=bs,lr=lr,loss=best,parameters=sum(t.numel() for t in net.parameters())),hist,net160
def evalat(net,pack,ix):
 return expit(m.logits(net,pack[0][ix],pack[1][ix]).astype(float))
def savenet(net,path):
 np.savez(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
def reloadnet(net,path):
 with np.load(path) as w:net.load_state_dict({k:torch.from_numpy(w[k]) for k in w})
 net.eval();return net
def choose(z,pack,it,iv,keepnets=False):
 table=[];hist=[];models={};arr={}
 for policy in POL:
  ps=[]
  for seed in m.SEEDS[:3]:
   net,inf,h,_=train(z,pack,it,iv,seed,policy)
   p=evalat(net,pack,iv);ps.append(p);arr[policy+'_'+str(seed)]=p
   hist.extend([dict(policy=policy,seed=seed,chosen=int(x['step']==inf['step']),**x) for x in h])
   if keepnets:models[policy,seed]=net
  t=stats(z.y[iv],np.mean(ps,0))
  table.append(dict(policy=policy,**t))
 best=min(table,key=lambda r:r['logloss'])['policy']
 return best,table,hist,models,arr
if __name__=='__main__':
 z=data();it=z.fit;iv=z.tune
 z.y=z.y.copy();z.y[~np.isin(np.arange(z.n),np.r_[it,iv])]=np.nan
 pack=prepare(z,it)
 best,table,hist,mods,arr=choose(z,pack,it,iv,True)
 folder=P/'policy';folder.mkdir(exist_ok=True)
 for (pol,se),net in mods.items():
  f=folder/f'{pol}_{se}.npz';savenet(net,f)
  re=reloadnet(standard(pack),f);assert np.array_equal(evalat(re,pack,iv),arr[pol+'_'+str(se)])
 np.savez(P/'policy_pred.npz',**arr)
 save(hist,'tune_history')
 print(save(table,'policy')[['policy','auc','ap','logloss','brier','slope']].round(6).to_string(index=False))
 (R/'policy.txt').write_text(best)
 print('Chosen',best)
