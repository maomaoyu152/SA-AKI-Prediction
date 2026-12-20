"""Independent gradient-chaining numerical review, aggregate reconciliation and local QC."""
from netplus import *
from scipy.special import logit
import json
# Midpoint rule instead of Gauss-Legendre. Derivative of logit of the mean by chain rule.
def chain(pack,idx,n=128):
 xx,ss=[v[idx].double() for v in pack]
 base=torch.zeros_like(xx)
 for hour in range(6):base[:,hour,58:87]=(hour+1.)/6.
 step=xx-base
 summ=torch.zeros_like(xx);summ_s=torch.zeros_like(ss)
 models=[load(pack,E/'main_Nine'/f'{seed}_9.npz').double().requires_grad_(False) for seed in range(3101,3111)]
 with np.load(W/'nt34/private/map_Nine_renal.npz') as f:beta=f['b'][1]
 for start in range(0,n,8):
  u=((torch.arange(start,start+8,dtype=torch.float64)+.5)/n)[:,None,None]
  a=(base+step*u[:,:,:,None]).reshape(-1,6,116).requires_grad_(True)
  b=(ss*u).reshape(-1,8).requires_grad_(True)
  ps=[model(a,b).sigmoid() for model in models]
  mean=sum(t.detach() for t in ps)/10
  w=beta/(mean*(1.-mean)*10*n)
  for p in ps:
   da,db=torch.autograd.grad(p,(a,b),grad_outputs=w)
   summ+=da.reshape(8,len(idx),6,116).sum(0);summ_s+=db.reshape(8,len(idx),8).sum(0)
 return (summ*step).numpy(),(summ_s*ss).numpy()
def verify():
 runs=[]
 for k in range(4):
  with np.load(V/f'netplus_ig{k}.npz') as a:runs.append(dict(a))
 vec=lambda key:np.concatenate([s[key] for s in runs])
 assert np.array_equal(vec('ids'),te)
 full=vec('dx');ds=vec('ds');ex=vec('ex')
 dx=full.reshape(len(te),6,4,29)
 with np.load(W/'nt34/private/map_Nine_renal.npz') as m1,np.load(W/'nt34/private/pred_late.npz') as pred:
  observed=pred['Nine_renal']
  ren=c.renal.iloc[te].to_numpy(float);r=np.where(np.isfinite(ren),ren,m1['fill'])
  assert np.allclose((r-m1['mean'])/m1['scale']*m1['b'][2:],ex)
  v=expit(vec('r0')+m1['b'][0]+ex.sum(1)+full.sum((1,2))+ds.sum(1))
  assert abs(v-observed).mean()<.001
 sel=np.arange(0,len(te),32)
 pack,_=transform(tr)
 checkx,checks=chain(pack,te[sel])
 ref=np.c_[full[sel].reshape(len(sel),-1),ds[sel]]
 comp=np.c_[checkx.reshape(len(sel),-1),checks]
 diff=abs(ref-comp);ratio=diff.sum()/abs(ref).sum()
 assert ratio<.03
 r=dict(n=len(sel),relative_l1=ratio,mean_abs=diff.mean(),max_abs=diff.max(),correlation=np.corrcoef(ref.ravel(),comp.ravel())[0,1])
 print(table([r],'ig_convergence').to_string(index=False))
 checks=[]
 def add(key,l,h):
  assert abs(l-h)<1.e-8
  checks.append([key,float(l),round(float(h),7),7,1])
 t=pd.read_csv(S/'netplus_ig.csv').set_index(['feature','hour'])
 for f,nm in enumerate(names):
  for h in range(6):
   row=t.loc[(nm,h+1)]
   comp=dx[:,h,:,f]
   add('a'+nm+str(h),abs(comp).sum()/len(te),row.abs_ig)
   add('s'+nm+str(h),comp.sum()/len(te),row.signed_ig)
   for n,k in enumerate(('value','mask','elapsed','count')):add(k+nm+str(h),np.mean(abs(comp[:,n])),row[k])
 q=pd.read_csv(S/'netplus_ig_context.csv')
 for j,k in enumerate(list(m.STATIC)+list(c.renal)):
  add('context'+k,abs(np.c_[ds,ex][:,j]).mean(),q[q.feature==k].abs_ig.item())
 n=pd.read_csv(S/'netplus_ig_check.csv').iloc[0]
 add('error',abs(v-observed).mean(),n.prob_error_mean)
 add('maxerror',abs(v-observed).max(),n.prob_error_max)
 add('net',abs(full).sum()/len(te),(t.abs_ig).sum())
 add('all',(abs(ds).sum()+abs(ex).sum()+abs(full).sum())/len(te),n.full_abs_ig)
 add('n',len(te),n.n)
 pd.DataFrame(checks,columns=['ref','raw','shown','places','scale']).to_csv(V/'netplus_ig_num.csv',index=False)
 spec=R/'netplus_ig.json'
 f=['netplus.py','netplus_ig.py','netplus_igcheck.py','plan.md']+['tables/netplus_'+key+'.csv' for key in ('ig','ig_check','ig_context','ig_convergence')]
 spec.write_text(json.dumps(dict(run='V36IG',checks=[dict(profile='numbers',csv='private/netplus_ig_num.csv',expected=29*6*6+18+5)],evidence=f)),encoding='utf-8')
 subprocess.run([sys.executable,'-I',str(Path(__file__).resolve().parents[2]/'workflow/qc.py'),'check',str(spec)],check=True)
if __name__=='__main__':verify()
