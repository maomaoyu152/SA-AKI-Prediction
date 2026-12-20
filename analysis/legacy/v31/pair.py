from core import *
# The same patient multiplicities are reused across models, including tied scores.
def boot(y,ps,comparisons,seed=812):
 n=len(y);assert np.isfinite(y).all()
 arr={};res=[];names=['auc','ap','brier','cap20']
 for key,p in ps.items():
  assert len(p)==n and np.isfinite(p).all()
  s,j=np.unique(-p,return_inverse=True);s=-s
  rng=np.random.default_rng(seed);rows=[]
  for first in range(0,2001,80):
   size=min(80,2001-first)
   ii=rng.integers(n,size=(size,n))
   if first==0:ii[0]=np.arange(n)
   flat=(np.arange(size)[:,None]*len(s)+j[ii]).ravel()
   a=np.bincount(flat,minlength=size*len(s)).reshape(size,-1)
   b=np.bincount(flat,weights=y[ii].ravel(),minlength=size*len(s)).reshape(size,-1)
   ca=a.cumsum(1);cb=b.cumsum(1);pos=cb[:,-1];neg=n-pos
   au=((cb-.5*b)*(a-b)).sum(1)/pos/neg
   ap=((cb/ca.clip(min=1))*b).sum(1)/pos
   br=((s**2*a+(1-2*s)*b).sum(1))/n
   cap=(np.clip((np.ceil(n*.2)-ca+a)/a.clip(min=1),0,1)*b).sum(1)/pos
   rows.append(np.column_stack([au,ap,br,cap]))
  arr[key]=np.vstack(rows)
  expected=stats(y,p)
  assert np.allclose(arr[key][0],[expected[m] for m in names],atol=1e-9)
 for l,r in [(k,'none') for k in arr]+comparisons:
  values=arr[l]-(arr[r] if r!='none' else 0)
  for i,k in enumerate(names):
   lo,hi=np.quantile(values[1:,i],[.025,.975])
   res.append(dict(left=l,right=r,n=n,events=int(y.sum()),metric=k,value=values[0,i],lo=lo,hi=hi))
 return pd.DataFrame(res)
if __name__=='__main__':
 z=data();a=np.load(P/'panel_cal.npz')
 dfs=[]
 for group,idx,gs in [('native',z.test,'ABC'),('common',indices(z,'D')[-1],'ABCD')]:
  ps={k:a[k][idx] for k in a if k[0] in gs and k not in ['C_Dynamic','C_GRU']}
  pairs=[(l+'_'+mo,r+'_'+mo) for l,r in zip(gs[1:],gs) for mo in ('LR','Static')]
  pairs += [(g+'_GRU',g+'_Static') for g in gs if g!='C']+[('B_GRU','A_GRU'),('B_GRU','C_Static')]
  if group=='common':pairs.extend([('D_Static','A_Static'),('D_GRU','A_GRU'),('D_GRU','B_GRU')])
  for g in gs:
   dyn='B' if g=='C' else g
   pairs.extend([(dyn+'_Dynamic',g+'_Static'),(g+'_Static',g+'_LR'),(dyn+'_GRU',g+'_LR')])
   if g!='C':pairs.append((dyn+'_GRU',dyn+'_Dynamic'))
  pairs.append(('B_Dynamic','A_Dynamic'))
  if group=='common':pairs.append(('D_Dynamic','B_Dynamic'))
  dfs.append(boot(z.y[idx],ps,pairs).assign(group=group))
 save(pd.concat(dfs),'paired')
