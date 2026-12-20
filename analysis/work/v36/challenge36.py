"""Fixed score challenge. Use the same patients in the respective paired contrasts."""
from fit36 import *
from estimate35 import calc
def test():
 Y=y[te];sec=(co.evtime-co.t).dt.total_seconds().to_numpy()
 r=co.iloc[te].reset_index(drop=True)
 with np.load(V/'flags.npz') as obj:f={k:v[te] for k,v in obj.items()}
 ar={k:load(k,'main') for k in ['Direct','LinearExt','NoCr','Renal12','Basic41','WideDirect','NoRatio','NoRef','Triad','NoStage','NoDetect','NoChange']}
 with np.load(A/'private/pred_late.npz') as q:ar.update(M0=q['Dyn_renal'],Nine=q['Nine_renal'])
 sens=[];results=[]
 def testset(g,ys,ps,lateflag=True,boot=True,seed=36):
  ys=ys.astype(float)
  for n,p in ps.items():
   res=ev.stats(ys,p)
   sens.append(dict(panel=g,model=n,**res))
  if not boot:return
  rng=np.random.default_rng(seed);B=2000
  n=len(ys);v={};keys=('auc','brier','ap','oe')
  for t in range(0,B,100):
   w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(100)],dtype=np.int16)
   if not t:w=np.vstack([np.ones(n,dtype=np.int16),w])
   for name,p in ps.items():
    tab=calc(w,ys,p,False)
    for key in keys:v.setdefault((name,key),[]).append(tab[key])
  for key in keys:
   u=np.concatenate(v['Direct',key])
   for tag in ['none']+[m for m in ps if m!='Direct']:
    est=u if tag=='none' else u-np.concatenate(v[tag,key])
    lo,hi=np.quantile(est[1:],[.025,.975])
    results.append(dict(panel=g,ref=tag,metric=key,estimate=est[0],lower=lo,upper=hi,reps=B))
 def choose(m,names=['Direct','M0','LinearExt','Nine']):
  return {n:np.asarray(ar[n])[m] for n in names}
 testset('late',Y,ar)
 cuts=[('drop_high',~f['high_now']),('drop_high_and_stage1',~f['high_now']&~c.z.visible1.to_numpy(bool)[te]),
 ('no_run_alone',~f['run_alone']),('no_ESRD_discharge_code',~f['esrd_late_code']),('no_late_first_cr_report',~f['late_report']),
 ('no_first_ref',r.source.ne('first').to_numpy()),('actual_and_strict',((r.kind=='A')&~((r.any_aki==r.index_time)|(r.any_aki<r.ready))).to_numpy())]
 for h in [1,2,3,6]:
  # Conditional survivor set; not recomputing a later score.
  m=~(sec[te]<=3600*h)
  alive=(r.dischtime>r.t+pd.Timedelta(hours=h))&(r.deathtime.isna()|(r.deathtime>r.t+pd.Timedelta(hours=h)))
  cuts.append(('event_free_alive_'+str(h)+'h',m&alive.to_numpy()))
 for label,m in cuts:
  testset(label,Y[m],choose(m),boot=label in ['drop_high','drop_high_and_stage1','event_free_alive_6h','actual_and_strict'])
 for typ in ['admission','wider']:
  m=~f[typ+'_early'];ys=f[typ+'_event'][m]
  testset(typ+'_relabel',ys,choose(m))
 for st,evmask in [('any_cr',r.crtime.notna()),('any_KRT',r.kt.notna()),('Cr_only',r.crtime.notna()&r.kt.isna()),('KRT_only',r.kt.notna()&r.crtime.isna())]:
  m=evmask.to_numpy()|(Y==0)
  testset(st,Y[m],choose(m),boot=False)
 with np.load(V/'transport.npz') as v:
  for part,ix in [('unit',allidx),('cross',te)]:
   pp={tag:v[part+'_'+tag][ix] for tag in ['Direct','LinearExt','Renal12','Basic41']}
   testset(part+'_pool',y[ix],pp)
   for k in uj:
    m=unit[ix]==k
    testset(part+'_'+k,y[ix][m],{t:p[m] for t,p in pp.items() if t in ['Direct','LinearExt']})
 for k,i,j in tjobs:
  ps={n:load(n,k) if k!='forward17' else ar[n][np.searchsorted(te,j)] for n in ['Direct','LinearExt']}
  testset(k,y[j],ps)
 st=save(sens,'sensitivity36');df=save(results,'paired36')
 mm=st.set_index(['panel','model'])
 for u in df.itertuples():
  val=mm.at[(u.panel,'Direct'),u.metric]
  if u.ref!='none':val-=mm.at[(u.panel,u.ref),u.metric]
  assert abs(val-u.estimate)<1e-8
 print(st.query("model=='Direct'")[['panel','n','events','auc','ap','brier','oe']].round(4).to_string(index=False))
 print(df.query("metric=='auc' and (ref=='LinearExt' or (ref=='M0' and panel in ['wider_relabel','admission_relabel','drop_high']) or (ref=='none' and panel in ['cross_pool','unit_pool']))").round(5).to_string(index=False))
 print(df.query("metric=='auc' and panel=='late'").round(5).to_string(index=False))
if __name__=='__main__':test()
