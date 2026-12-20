from core import *
import torch
from torch import nn
from scipy.stats import spearmanr
M=P/'timing';M.mkdir(exist_ok=True)
class Flex(nn.Module):
 def __init__(self,w,s,h):
  super().__init__()
  self.rnn=nn.GRU(w,h,batch_first=True)
  self.head=nn.Sequential(nn.Linear(h+s,16),nn.ReLU(),nn.Dropout(.15),nn.Linear(16,1))
 def forward(self,a,s):
  return self.head(torch.cat([self.rnn(a)[1][-1],s],dim=1)).flatten()
def batch(z,name,seed):
 x=z.x;c=z.counts
 if name.startswith('horizon'):
  h=int(name[-1]);x=x[:,:h];c=c[:,:h]
 if name=='shuffle':
  order=np.random.default_rng(18000+seed).random((len(x),6)).argsort(1)
  k=np.arange(len(x))[:,None]
  x=x[k,order];c=c[k,order]
  assert np.array_equal(np.sort(x,axis=1),np.sort(z.x,axis=1),equal_nan=True)
  assert np.array_equal(c.sum(1),z.counts.sum(1))
 return m.inputs(x,c,z.s,z.fit,drop_mask=name=='no_monitor',mask_only=name=='monitor')
def run():
 z=data();y=z.y.copy();y[~z.d.split.isin(['fit','tune'])]=np.nan
 history=[];meta=[];raw={}
 for name in ['hidden8','hidden16','horizon2','horizon4','shuffle','monitor','no_monitor']:
  out=[]
  for seed in m.SEEDS:
   a,s,prep=batch(z,name,seed)
   dim={'hidden8':8,'hidden16':16}.get(name,32)
   factory=m.make_model
   try:
    if dim!=32:m.make_model=lambda a,s,decay=False:Flex(a.shape[-1],s.shape[-1],dim)
    p,r,h,net=m.train_gru(a,s,z.fit,z.tune,y,seed)
    f=M/f'{name}_{seed}.npz';np.savez(f,**prep,**{'net_'+k:v.numpy() for k,v in net.state_dict().items()})
    nt=m.make_model(a,s)
    with np.load(f) as b:nt.load_state_dict({k[4:]:torch.from_numpy(b[k]) for k in b if k.startswith('net_')})
    p2=expit(m.logits(nt,a,s).astype(float))
    assert np.array_equal(p2,p)
    assert abs(log_loss(y[z.tune],p[z.tune])-min(u['tune_loss'] for u in h))<1.1e-6
   finally:m.make_model=factory
   out.append(p);history.extend([dict(study=name,**row) for row in h]);meta.append(dict(study=name,**r))
  raw[name]=np.array(out)
  print(name,'verified',flush=True)
 np.savez(P/'timing.npz',**raw)
 save(history,'timing_history');save(meta,'timing_fits')
def attr():
 t=pd.read_csv('summary/model_ig_seeds.csv')
 a=t.pivot(index='feature',columns='seed',values='mean_abs')
 assert a.shape==(43,10)
 r=a.rank(ascending=False,method='average')
 q=[dict(seed1=i,seed2=j,rho=spearmanr(a[i],a[j]).statistic,shared_top5=len(set(a[i].nlargest(5).index)&set(a[j].nlargest(5).index))) for i in a for j in a if j>i]
 save(q,'ig_pairs')
 save(pd.DataFrame(dict(feature=r.index,rank_med=r.median(axis=1),rank_min=r.min(axis=1),rank_max=r.max(axis=1),top5_n=(r<=5).sum(axis=1))).sort_values('rank_med'),'ig_consistency')
 print(pd.DataFrame(q)[['rho','shared_top5']].describe())
if __name__=='__main__':attr();run()
