from engine import *
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from gru_time import Flex
KINDS=['standard','small8','small16','decay','fusion','mlp','shuffle']
DROPS=['no_abx','no_pressor','no_tx']
F=P/'nets';F.mkdir(exist_ok=True)
def columns(z,drop):
 assert drop in DROPS+['full']
 return [i for i,k in enumerate(z.names) if not (drop=='no_tx' and k.startswith('m_') or drop=='no_abx' and k=='m_abx' or drop=='no_pressor' and k=='m_pressor')]
def design(z,it,kind,seed,drop='full'):
 keep=columns(z,drop)
 x=z.x[:,:,keep];c=z.counts[:,:,keep]
 if kind=='shuffle':
  idx=np.arange(len(x))[:,None]
  order=np.random.default_rng(18000+seed).random((len(x),6)).argsort(1)
  x=x[idx,order];c=c[idx,order]
  assert np.array_equal(c.sum(1),z.counts[:,:,keep].sum(1))
 s=np.column_stack([z.s,z.first[:,keep]]) if kind in ['fusion','mlp','shuffle'] else z.s
 a,b,_=m.inputs(x,c,s,it)
 return a,b
class Fusion(nn.Module):
 def __init__(self,w,q,rec):
  super().__init__()
  self.tab=nn.Sequential(nn.Linear(q,16),nn.ReLU(),nn.Dropout(.15))
  self.rnn=nn.GRU(w,32,batch_first=True) if rec else None
  self.head=nn.Sequential(nn.Linear(48 if rec else 16,16),nn.ReLU(),nn.Dropout(.15),nn.Linear(16,1))
 def forward(self,x,s):
  t=self.tab(s)
  if self.rnn is not None:t=torch.cat([t,self.rnn(x)[1][-1]],dim=1)
  return self.head(t).flatten()
def factory(pack,kind):
 a,s=pack;w=a.shape[-1];q=s.shape[-1]
 if kind in ['small8','small16']:return Flex(w,q,int(kind[5:]))
 if kind in ['fusion','mlp','shuffle']:return Fusion(w,q,kind!='mlp')
 assert kind in ['standard','decay']
 return m.make_model(a,s,kind=='decay')
def init():
 global z
 z=data();z.y=z.y.copy();z.y[~np.isin(np.arange(z.n),np.r_[z.fit,z.tune])]=np.nan
def run(job):
 drop,kind,seed=job;policy=(R/'policy.txt').read_text().strip()
 pack=design(z,z.fit,kind,seed,drop)
 tag=dict(drop=drop,kind=kind,seed=seed,policy=policy)
 t=perf_counter()
 reuse=drop=='full' and kind=='standard' and seed in m.SEEDS[:3]
 if reuse:
  net=reloadnet(factory(pack,kind),P/'policy'/f'{policy}_{seed}.npz')
  d=pd.read_csv(S/'tune_history.csv');d=d[(d.policy==policy)&(d.seed==seed)]
  b=d[d.chosen==1].iloc[0];hist=d[['step','fit_batch_loss','tune_loss','tune_auc','active']].to_dict('records')
  info=dict(step=int(b.step),stop=int(d.step.max()),batch=POL[policy][0],lr=POL[policy][1],loss=b.tune_loss,parameters=sum(t.numel() for t in net.parameters()))
 else:
  net,info,hist,_=train(z,pack,z.fit,z.tune,seed,policy,kind,factory=factory)
 seconds=np.nan if reuse else perf_counter()-t
 name=drop+'_'+kind
 path=F/f'{name}_{seed}.npz';savenet(net,path)
 t=perf_counter();p=expit(m.logits(net,*pack).astype(float));infer=perf_counter()-t
 assert np.isfinite(p).all() and np.array_equal(p,expit(m.logits(reloadnet(factory(pack,kind),path),*pack).astype(float)))
 tst=stats(z.y[z.tune],p[z.tune]);assert abs(tst['logloss']-info['loss'])<1e-7
 rec=dict(**tag,**info,fit_s=seconds,inference_s=infer,reused=int(reuse),fit_auc=roc_auc_score(z.y[z.fit],p[z.fit]),**tst)
 return rec,[dict(**tag,**h,chosen=int(h['step']==info['step'])) for h in hist],p
def main(phase,nproc):
 init();items=[('full',k) for k in KINDS] if phase=='full' else [(d,k) for d in DROPS for k in ['standard','fusion','decay']]
 jobs=[(d,k,s) for d,k in items for s in m.SEEDS]
 rows=[];hist=[];arr={};tune=[]
 with ProcessPoolExecutor(nproc,initializer=init) as pool:
  for rec,h,p in pool.map(run,jobs):
   rows.append(rec);hist.extend(h)
   key=rec['drop']+'_'+rec['kind'];arr.setdefault(key,[]).append(p)
   if len(arr[key])==10:
    avg=np.mean(arr[key],0)
    tune.append(dict(model=key,fit_auc=roc_auc_score(z.y[z.fit],avg[z.fit]),**stats(z.y[z.tune],avg[z.tune])))
    print(key,round(tune[-1]['auc'],4),flush=True)
 np.savez(P/(phase+'.npz'),**arr)
 save(tune,phase+'_tune');save(hist,phase+'_history');save(rows,phase+'_fits')
if __name__=='__main__':
 assert sys.argv[1] in ['full','restricted']
 main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 3)
