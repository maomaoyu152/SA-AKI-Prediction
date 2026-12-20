"""Post hoc paired contrasts after compact model results. Same subjects and folds as estimate35."""
from estimate35 import *
from compact35 import design,lgb
def cand(sample,tag):
 ar=np.full((3,len(d)) if sample=='full' else (1,len(te)),np.nan)
 for k,i,j in (fulljobs if sample=='full' else [jobs[0]]):
  with np.load(V/'candidates'/tag/(k+'.npz')) as h:
   assert np.array_equal(h['io'],j)
   if k=='main':ar[0]=h['pred']
   else:ar[int(k[1]),j]=h['pred']
 assert np.isfinite(ar).all()
 return ar
def replay():
 x,feat,sets=design();z=c.z
 base=np.column_stack([z.visible1,z.no_pre,np.log(np.clip(z.base,.2,15)),np.log(np.clip(z.ratio,.25,5)),np.clip(z.change,-2,3),z.change.isna().astype(float),np.log1p(np.clip(z.lag,0,72)),np.log1p(z.n48),z.hist_source,z.first_source])
 assert np.allclose(base,c.renal,equal_nan=True)
 rows=[]
 for tag in ['M3direct','M4direct']:
  ar=np.c_[x[:,[feat.index(n) for n in sets[tag]]],base]
  assert ar.shape[1] in [51,28] and not any('_m_' in a for a in sets[tag])
  for k,i,j in fulljobs+[jobs[0]]:
   pth=V/'candidates'/tag
   with np.load(pth/(k+'.npz')) as h:
    fill=pd.DataFrame(ar[i]).median().fillna(0).values
    assert np.allclose(fill,h['fill0'])
    lgbm=lgb.Booster(model_file=str(pth/(k+'.txt')))
    l=lgbm.predict(np.where(np.isfinite(ar[j]),ar[j],fill),raw_score=True,num_threads=1)
    a,b=h['b'];q=expit(a+b*logit(h['oof']))
    err=abs(expit(a+b*l)-h['pred']).max()
    assert max(abs(sum(q-y[i])),abs((q-y[i])@logit(h['oof'])))<1e-6 and err<1e-9
    rows.append(dict(tag=tag,job=k,inputs=ar.shape[1],alpha=a,beta=b,max_replay_error=err))
 save(rows,'s3_replay')
def paired(sample):
 full=sample=='full';ix=allidx if full else te;Y=y[ix];n=len(ix)
 rng=np.random.default_rng(201218+int(full))
 ws=np.empty((B+1,n),dtype=np.int16);ws[0]=1
 for k in range(1,B+1):ws[k]=np.bincount(rng.integers(n,size=n),minlength=n)
 folds=[(int(k[1]),j) for k,i,j in fulljobs] if full else [(0,np.arange(n))]
 pr=pred(sample)
 ar={'M0':pr['Dyn_renal'],'Nine':pr['Nine_renal'],**{m:cand(sample,m) for m in ['M3direct','M4direct','M3']}}
 def worker(t):
  v={}
  for r,j in folds:
   for pos in range(0,B+1,96):
    h=calc(ws[pos:pos+96,j],Y[j],ar[t][r,j],False)
    for m,vals in h.items():v.setdefault(m,np.zeros(B+1))[pos:pos+len(vals)]+=vals/len(folds)
  return t,v
 with ThreadPoolExecutor(4) as pool:stats=dict(pool.map(worker,ar))
 out=[]
 for tag,ref in [(t,'none') for t in ['M3direct','M4direct','M3']]+[('M3direct',t) for t in ['M0','M3','Nine','M4direct']]+[('M4direct','M0'),('M3','M0')]:
  for metric,val in stats[tag].items():
   res=val if ref=='none' else val-stats[ref][metric]
   lo,hi=np.quantile(res[1:],[.025,.975])
   out.append(dict(sample=sample,left=tag,right=ref,metric=metric,estimate=res[0],lower=lo,upper=hi,reps=B))
 df=save(out,'s3_ci_'+sample)
 dt=pd.read_csv(T/'s3_compare.csv').query('sample==@sample').set_index('tag')
 for t in ['M3direct','M4direct','M3','M0']:
  for m,q in stats[t].items():assert abs(dt.at[t,m]-q[0])<1e-9
 print(df.query("left=='M3direct' and right in ['none','M0'] and metric in ['auc','ap','brier']").round(6).to_string(index=False))
 if not full:groups(Y,ix,ar)
def groups(Y,ix,ar):
  n=len(Y)
  coh=pd.read_parquet(oldP/'cohort.parquet').iloc[ix].reset_index(drop=True);z=c.z.iloc[ix].reset_index(drop=True)
  gr={'all':np.ones(n,bool),'visible1':z.visible1.eq(1),'no_pre':z.no_pre.eq(1),'known0':(z.no_pre+z.visible1).eq(0),'no_tie_ready':~((coh.any_aki==coh.index_time)|(coh.any_aki<coh.ready)),'no_early1':coh.earlystage.fillna(0).ne(1),'no_first':coh.source.ne('first'),'actual':coh.kind.eq('A')}
  ls=[]
  for name,g in gr.items():
   assert sum(g)>0
   for tag in ar:
    ls.append(dict(group=name,tag=tag,**ev.stats(Y[g],ar[tag][0,g])))
  print(save(ls,'s3_late_groups').query("tag=='M3direct'")[['group','n','events','auc','observed','predicted','oe']].round(4).to_string(index=False))
if __name__=='__main__':
 replay()
 for sample in ['full','late']:paired(sample)
