from cal34 import *
from scipy.stats import rankdata
tags=['Simple']+[m+'_'+s for m in ['Nine','Long','Perm','Standard','Dyn','Stat','FullDyn','WithTx','Perm12','Std12'] for s in ['logit','stage','renal']]
def late_preds():
 a=dict(np.load(P/'pred_late.npz'));a.update(dict(np.load(P/'matched12.npz')))
 return a
def boot(yy,ps,pairs,seed=1175,nboot=2000):
 out={};n=len(yy);metrics=['auc','ap','brier','oe','cap20','nb05','nb10','nb15']
 for name,p in ps.items():
  scores,j=np.unique(-p,return_inverse=True);scores=-scores
  rows=[];rng=np.random.default_rng(seed)
  for start in range(0,nboot+1,50):
   k=min(50,nboot+1-start);ii=rng.integers(n,size=(k,n))
   if start==0:ii[0]=np.arange(n)
   ix=(np.arange(k)[:,None]*len(scores)+j[ii]).ravel()
   a=np.bincount(ix,minlength=k*len(scores)).reshape(k,-1)
   b=np.bincount(ix,weights=yy[ii].ravel(),minlength=k*len(scores)).reshape(k,-1)
   ca=a.cumsum(1);cb=b.cumsum(1);pos=cb[:,-1]
   auc=((cb-.5*b)*(a-b)).sum(axis=1)/pos/(n-pos)
   ap=((cb/ca.clip(min=1))*b).sum(axis=1)/pos
   br=(a*scores**2+b*(1-2*scores)).sum(1)/n
   oe=pos/((a*scores).sum(1))
   cap=(np.clip((np.ceil(n*.2)-ca+a)/a.clip(min=1),0,1)*b).sum(1)/pos
   net=[]
   for t in [.05,.10,.15]:
    cnt=np.count_nonzero(scores>=t)
    if cnt:
     tp=cb[:,cnt-1];fp=ca[:,cnt-1]-tp
     net.append((tp-fp*t/(1-t))/n)
    else:net.append(np.zeros(k))
   rows.append(np.column_stack([auc,ap,br,oe,cap]+net))
  out[name]=np.vstack(rows)
  st=ev.stats(yy,p)
  assert np.allclose(out[name][0],[st[key] for key in metrics[:5]]+[ev.effects(yy,p,t)['nb'] for t in [.05,.10,.15]],rtol=1.e-8,atol=1.e-10)
 summ=[]
 for l,r in [(k,'none') for k in ps]+pairs:
  a=out[l]-(out[r] if r!='none' else 0)
  for k,m in enumerate(metrics):
   lo,hi=np.quantile(a[1:,k],[.025,.975])
   summ.append(dict(left=l,right=r,metric=m,n=n,events=int(yy.sum()),value=a[0,k],lo=lo,hi=hi))
 return pd.DataFrame(summ)
def groupdata(aa):
 ret=[];yr=y[te];vz=z.visible1.to_numpy()[te];miss=z.no_pre.to_numpy()[te]
 c=pd.read_parquet(oldP/'cohort.parquet').iloc[te].reset_index(drop=True)
 assert np.array_equal(c.stay_id,d.stay_id.iloc[te])
 groups={'visible1':vz==1,'no_pre':miss==1,'measured_without1':(miss+vz)==0,'early_record':c.earlystage.eq(1),'lab18':c.lastfollow.ge(c.e-pd.Timedelta(hours=6))&~c.death24&c.dischtime.ge(c.e),'actual':c.kind.eq('A'),'noED':~c.kind.eq('E'),'male':c.male==1,'female':c.male==0,'older':c.age.ge(65),'younger':c.age.lt(65),'no_tie_late':(c.any_aki!=c.index_time)&~(c.any_aki<c.ready)}
 for g,m in groups.items():
  ix=np.flatnonzero(m);yy=yr[ix]
  for tag in tags:
   p=aa[tag][ix];st=ev.stats(yy,p)
   ret.append(dict(group=g,tag=tag,**st))
  if g in ['visible1','no_pre','measured_without1']:
   sel=['Nine_logit','Nine_stage','Nine_renal','Long_logit','Long_stage','Long_renal','Dyn_stage','Dyn_renal','Stat_stage','WithTx_logit','Simple']
   bc=boot(yy,{n:aa[n][ix] for n in sel},[('Long_stage','Long_logit'),('Nine_renal','Nine_logit')])
   save(bc,'ci_'+g)
 gr=pd.DataFrame(ret);save(gr,'late_groups')
 print(gr.query("group in ['visible1','no_pre','measured_without1'] and tag in ['Long_logit','Long_stage','Long_renal','Nine_renal','Dyn_stage']").filter(items='group tag n events observed predicted oe auc brier'.split()).round(4).to_string(index=False))
def utility(aa):
 yr=y[te];dca=[];caps=[];bins=[]
 for name,p in aa.items():
  for k in range(1,31):
   t=k/100;flag=p>=t;tp=int(yr[flag].sum());fp=int(flag.sum()-tp)
   dca.append(dict(tag=name,tp=tp,fp=fp,above=tp+fp,none_nb=0,**ev.effects(yr,p,t)))
  for q in [.1,.2]:
   hit,ppv,n=ev.cap(yr,p,q)
   caps.append(dict(tag=name,capacity=q,review=n,tp=hit*yr.sum(),false_alerts=n-hit*yr.sum(),miss=yr.sum()*(1-hit),sensitivity=hit,ppv=ppv))
  for k,ix in enumerate(np.array_split(np.argsort(p,kind='stable'),10)):
   bins.append(dict(tag=name,bin=k+1,n=len(ix),events=int(yr[ix].sum()),observed=yr[ix].mean(),predicted=p[ix].mean(),minimum=p[ix].min(),maximum=p[ix].max()))
 save(dca,'clinical_net_benefit');save(caps,'review_capacity');save(bins,'late_deciles')
def averages(aa):
 yr=y[te]
 pairs=[('Nine_renal','Dyn_renal'),('Nine_renal','Stat_renal'),('Nine_renal','Standard_renal'),('Nine_renal','Perm_renal'),('Nine_renal','Nine_logit'),('Long_stage','Nine_renal'),('Long_stage','Nine_stage'),('Long_stage','Long_logit'),('Long_stage','WithTx_logit'),('Long_stage','WithTx_stage'),('Long_stage','Dyn_stage'),('Long_stage','Stat_stage'),('Long_stage','Std12_stage'),('Long_stage','Perm12_stage'),('Long_stage','FullDyn_logit'),('Long_renal','Dyn_renal'),('Long_renal','Perm12_renal'),('Long_logit','Perm12_logit'),('Long_stage','Simple'),('Nine_renal','Simple'),('Long_logit','WithTx_logit'),('Long_logit','Nine_logit'),('Long_stage','FullDyn_stage')]
 ci=boot(yr,{k:aa[k] for k in tags},pairs);save(ci,'late_intervals')
 print(ci.query("metric=='auc' & right!='none'").round(5).to_string(index=False))
def timeupdate(aa):
 # Recalibrate only on earlier post-development cases then freeze for final era.
 lo=d.lo.values[te];hi=d.hi.values[te]
 a=np.flatnonzero(hi<=2019);b=np.flatnonzero(lo>=2020)
 assert hi[a].max()<lo[b].min() and not np.intersect1d(a,b).size
 yy=y[te];rows=[];arr={};params=[];groups=[]
 for tag in tags:
  x=aa[tag];alpha=brentq(lambda t:expit(ev.lg(x[a])+t).mean()-yy[a].mean(),-35,35)
  slope=ev.line(yy[a],x[a])
  params.append(dict(tag=tag,update_n=len(a),update_e=int(yy[a].sum()),excluded_cross=len(te)-len(a)-len(b),test_n=len(b),test_e=int(yy[b].sum()),offset=alpha,alpha=slope[0],beta=slope[1]))
  for kind,p in [('locked',x[b]),('offset',expit(ev.lg(x[b])+alpha)),('logit',ev.calibrate(slope,x[b]))]:
   rows.append(dict(tag=tag,calibration=kind,**ev.stats(yy[b],p)))
   arr[tag+'_'+kind]=p
   for name,g in [('visible1',z.visible1.values[te[b]]==1),('no_pre',z.no_pre.values[te[b]]==1),('measured_without1',(z.visible1.values[te[b]]+z.no_pre.values[te[b]])==0)]:
    groups.append(dict(tag=tag,calibration=kind,group=name,n=int(g.sum()),events=int(yy[b][g].sum()),observed=yy[b][g].mean(),predicted=p[g].mean(),oe=yy[b][g].sum()/p[g].sum()))
 save(params,'timeupdate_params');save(rows,'timeupdate');save(groups,'timeupdate_groups')
 np.savez(P/'timeupdate.npz',ia=te[a],ib=te[b],**arr)
 names=['Nine_renal','Long_stage','Long_logit','Dyn_stage','Stat_stage','Dyn_renal']
 ci=boot(yy[b],{k+'_'+suffix:arr[k+'_'+suffix] for k in names for suffix in ['locked','offset','logit']},[(k+'_'+s,k+'_locked') for k in names for s in ['offset','logit']])
 save(ci,'timeupdate_intervals')
 print(pd.DataFrame(rows).query("tag in ['Nine_renal','Long_stage','Dyn_stage']").filter(items='tag calibration n events observed predicted oe slope auc brier'.split()).round(5).to_string(index=False))
if __name__=='__main__':
 aa=late_preds();utility(aa);groupdata(aa);timeupdate(aa);averages(aa)
