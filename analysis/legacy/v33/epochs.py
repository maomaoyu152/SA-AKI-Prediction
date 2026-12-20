from neural import *
import neural as lib
from sklearn.metrics import log_loss
L=P/'epochs';L.mkdir(exist_ok=True)
arms=['GRU','Decay','Fusion','MLP','Shuffle']
epochs=[12,18,24,30,36]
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
   if step in steps:
    row=dict(step=step,batchloss=total/n)
    if v is not None:
     l=m.logits(net,pack[0][v],pack[1][v]).astype(float)
     row.update(vloss=np.mean(np.logaddexp(0,l)-y[v]*l),vauc=nw.roc_auc_score(y[v],l))
     if step in steps:p.append(expit(l))
    h.append(row);total=0.;n=0
   if step==max(steps):break
 return net.eval(),h,p
def augjobs():
 d=load()
 for key,i,j in jobs(d):
  if key.startswith('r0') or key=='main':
   for model in arms:yield key,i,j,model
def one(job):
 key,i,j,model=job;z=lib.z;name=key+'_'+model
 start=perf_counter();y=np.full(z.n,np.nan);y[i]=z.y[i];kind=kinds[model];dest=L/name;dest.mkdir(exist_ok=True)
 raw=np.full((len(epochs),z.n),np.nan);fit=[];out=[];loss=[]
 for f,(a,b) in enumerate(inner(i,y)):
  pack,_=design(z,a,kind,3101,'full')
  steps=np.array(epochs)*int(np.ceil(len(a)/128))
  net,h,p=fitnet(y,pack,kind,a,3101,list(steps),v=b)
  raw[:,b]=p
 assert np.isnan(raw[:,j]).all()
 loss=[log_loss(y[i],p) for p in raw[:,i]]
 best=np.argmin(loss);chosen=epochs[best];st=chosen*int(np.ceil(len(i)/128))
 seeds=m.SEEDS[:10 if key=='main' else 1]
 for seed in seeds:
  pack,t=design(z,i,kind,seed,'full')
  if seed==3101:np.savez(dest/'scale.npz',**t)
  net,h,p=fitnet(y,pack,kind,i,seed,[st])
  path=dest/f'{seed}.npz';nw.savenet(net,path)
  v=nw.evalat(net,pack,j)
  assert np.array_equal(v,nw.evalat(nw.reloadnet(nw.factory(pack,kind),path),pack,j))
  out.append(v);fit.append(nw.evalat(net,pack,i))
 np.savez(L/(name+'.npz'),it=i,iv=i,io=j,fit=np.mean(fit,0),pred=np.mean(out,0),seedpred=out,oof=raw[best,i],grid=raw[:,i],seeds=seeds,steps=st,chosen=chosen)
 return dict(job=key,model='Long'+model,chosen=chosen,steps=st,nseeds=len(seeds),elapsed=perf_counter()-start,**{'loss'+str(k):l for k,l in zip(epochs,loss)})
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3,initializer=setup) as ex:
  table=[]
  for f in as_completed([ex.submit(one,u) for u in augjobs()]):
   r=f.result();table.append(r);print(r['job'],r['model'],r['chosen'],round(r['elapsed'],1),flush=True)
 a=save(table,'s6_epochs')
 rows=[];d=load()
 for key,i,j,model in augjobs():
  p=np.load(L/(key+'_'+model+'.npz'));r=a[(a.job==key)&(a.model=='Long'+model)].iloc[0]
  loss=[-np.mean(np.log(np.where(d.y.values[i]==1,pr,1-pr))) for pr in p['grid']]
  idx=np.argmin(loss)
  assert np.array_equal(i,p['iv']) and np.array_equal(p['io'],j) and epochs[idx]==r.chosen
  assert np.array_equal(p['grid'][idx],p['oof']) and np.array_equal(p['pred'],p['seedpred'].mean(0))
  rows.append((key+'_'+model,loss[idx],round(r['loss'+str(r.chosen)],7),7,1))
 check('epochs',rows,['epochs.py','addendum.md','neural.py','tables/s6_epochs.csv'],30)
