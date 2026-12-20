from common34 import *
import neural as nl,epochs,trees
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.metrics import log_loss
torch=nl.torch;torch.set_num_threads(1)
N=P/'fit';N.mkdir(exist_ok=True)
def setup():
 nl.P=oldP;nl.setup();z=nl.z
 keep=nl.nw.columns(z,'no_tx');z.x=z.x[:,:,keep];z.counts=z.counts[:,:,keep];z.first=z.first[:,keep];z.names=[z.names[a] for a in keep]
 assert len(keep)==29 and all(not k.startswith('m_') for k in z.names)
def net_task(key,i,j,mode):
 start=time.time();z=nl.z;dest=N/f'{key}_{mode}.npz'
 longdest=N/f'{key}_Long.npz'
 if dest.exists() and (mode!='Nine' or longdest.exists()):return key,mode,'cached'
 label=np.full(len(y),np.nan);label[i]=y[i]
 kind='standard' if mode=='Standard' else 'decay'
 design='permdecay' if mode=='Perm' else kind
 path=N/f'{key}_{mode}';path.mkdir(exist_ok=True)
 grid=[9,12,18,24,30,36] if mode=='Nine' and key!='main' else [9]
 raw=np.full((len(grid),len(d)),np.nan)
 for fold,(a,b) in enumerate(fold33.inner(i,label)):
  pack,_=nl.design(z,a,design,3101,'full')
  steps=[int(k*np.ceil(len(a)/128)) for k in grid]
  _,_,p=epochs.fitnet(label,pack,kind,a,3101,steps,v=b)
  raw[:,b]=p
 assert np.isnan(raw[:,j]).all() and np.isfinite(raw[:,i]).all()
 losses=[log_loss(label[i],p) for p in raw[:,i]]
 chosen=[0]+([1+int(np.argmin(losses[1:]))] if len(grid)>1 else [])
 seeds=nl.m.SEEDS[:10 if key=='main' else 3]
 fits={k:[] for k in chosen};test={k:[] for k in chosen}
 for seed in seeds:
  pack,trans=nl.design(z,i,design,seed,'full')
  if seed==3101 or mode=='Perm':np.savez(path/f'scale_{seed}.npz',**trans)
  torch.manual_seed(seed);net=nl.nw.factory(pack,kind)
  opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
  a,s=pack[0][i],pack[1][i];yy=torch.tensor(label[i],dtype=torch.float32)
  assert all(torch.isfinite(t).all() for t in [a,s,yy])
  for ep in range(1,grid[chosen[-1]]+1):
   for b in torch.randperm(len(i)).split(128):
    net.train();opt.zero_grad(set_to_none=True)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(net(a[b],s[b]),yy[b]);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
   if ep in [grid[k] for k in chosen]:
    k=grid.index(ep);net.eval();file=path/f'{seed}_{ep}.npz'
    nl.nw.savenet(net,file);out=nl.nw.evalat(net,pack,j)
    seedstate=torch.get_rng_state()
    assert np.array_equal(out,nl.nw.evalat(nl.nw.reloadnet(nl.nw.factory(pack,kind),file),pack,j))
    torch.set_rng_state(seedstate)
    fits[k].append(nl.nw.evalat(net,pack,i));test[k].append(out)
 for k in chosen:
  target=dest if k==0 else longdest
  np.savez(target,it=i,io=j,iv=i,pred=np.mean(test[k],0),fit=np.mean(fits[k],0),oof=raw[k,i],seedpred=test[k],seeds=seeds,chosen=grid[k],grid=grid,losses=losses)
 if mode=='Nine' and key=='main':
  with np.load(oldP/'epochs/main_NoTxDecay.npz') as p:
   assert np.array_equal(i,p['it']) and np.array_equal(j,p['io']) and int(p['chosen'])==12
  shutil.copyfile(oldP/'epochs/main_NoTxDecay.npz',longdest)
 return key,mode,[grid[k] for k in chosen],round(time.time()-start,1)
def tree_task():
 trees.P=oldP;x,feat=trees.space(d)['Dynamic'];sel=['_m_' not in f for f in feat];x=x[:,sel];feat=np.array(feat)[sel].tolist()
 assert len(feat)==298
 trees.P=N;trees.ROOT=N/'trees'
 for key,i,j in jobs:
  tgt=N/(f'tree_{key}_NoTxDynamic.npz')
  if tgt.exists():continue
  if key=='main':shutil.copyfile(oldP/'tree_main_NoTxDynamic.npz',tgt);continue
  yy=np.full(len(y),np.nan);yy[i]=y[i]
  _,row=trees.task(key,'NoTxDynamic',x,feat,yy,i,j)
  (trees.ROOT/(key+'_NoTxDynamic')/'params.json').write_text(json.dumps(row),'utf8')
  with np.load(tgt) as u:assert np.allclose(trees.replay(trees.ROOT/f'{key}_NoTxDynamic','final',x,feat,j),u['pred'],atol=1e-10)
 return 'trees done'
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
  fs=[pool.submit(tree_task)]+[pool.submit(net_task,k,i,j,n) for k,i,j in jobs for n in ['Nine','Perm','Standard']]
  for f in as_completed(fs):print(f.result(),flush=True)
