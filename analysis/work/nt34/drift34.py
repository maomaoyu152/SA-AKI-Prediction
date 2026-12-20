from clinical34 import *
def run():
 o=dict(np.load(P/'oof_dev.npz'))
 a=late_preds()
 # OOF calibration on repeated outer-fold predictions, instead of a single inner split
 alt=[];detail=[];bmap={}
 for model in models:
  oof=o[model+'_raw'].mean(0)
  for kind in ['logit','stage','renal']:
   n=model+'_'+kind
   fit=fitted(tr,oof,kind)
   p=apply(fit,te,a[model+'_raw'])
   bmap[n]=p
   for how,prob in [('inner',a[n]),('outer',p)]:
    alt.append(dict(tag=n,method=how,**ev.stats(y[te],prob)))
    for g,m in [('visible1',z.visible1.values==1),('no_pre',z.no_pre.values==1),('known0',(z.no_pre.values+z.visible1.values)==0)]:
     ix=m[te]
     detail.append(dict(tag=n,method=how,group=g,n=ix.sum(),events=y[te][ix].sum(),observed=y[te][ix].mean(),predicted=prob[ix].mean(),oe=y[te][ix].sum()/prob[ix].sum()))
 save(alt,'oof_calibration');save(detail,'oof_groups');np.savez(P/'outer_maps.npz',**bmap)
 print(pd.DataFrame(alt).query("tag in ['Long_logit','Long_stage','Nine_renal','Dyn_renal','Dyn_stage']").filter(items='tag method auc ap brier oe slope predicted'.split()).round(5).to_string(index=False))
 # update demonstrated on the later era only. No target-period prevalence used.
 with np.load(P/'timeupdate.npz') as u:ia=u['ia'];ib=u['ib']
 assert np.intersect1d(ia,ib).size==0 and not np.intersect1d(np.r_[ia,ib],tr).size
 assert d.hi.values[ia].max()<d.lo.values[ib].min()
 v=z.visible1.to_numpy();h=z.no_pre.to_numpy()
 labels=['Nine_renal','Long_stage','Long_logit','Dyn_renal','Dyn_stage','Stat_stage']
 store={};gr=[];co=[];rows=[]
 for tag in labels:
  pred=np.full(len(y),np.nan);pred[te]=a[tag]
  sm=np.column_stack([np.ones(len(d)),v,h])
  # weak shrinkage of subgroup offsets toward a common shift; 4 penalty fixed
  b=np.zeros(3);pen=np.array([0.,4.,4.])
  for _ in range(50):
   q=expit(ev.lg(pred[ia])+sm[ia]@b);grad=sm[ia].T@(q-y[ia])+b*pen
   if np.max(abs(grad))<1e-8:break
   b-=np.linalg.solve((sm[ia].T*(q*(1-q)))@sm[ia]+np.diag(pen),grad)
  assert np.max(abs(grad))<1e-8
  co.append(dict(tag=tag,base=b[0],extra1=b[1],extra_missing=b[2]))
  for mode,prob in [('locked',pred[ib]),('partial',expit(ev.lg(pred[ib])+sm[ib]@b))]:
   store[tag+'_'+mode]=prob
   rows.append(dict(tag=tag,method=mode,**ev.stats(y[ib],prob)))
   for group,flag in [('visible1',v==1),('no_pre',h==1),('known0',(v+h)==0)]:
    for part,j,pp in [('updating',ia,pred[ia]),('evaluation',ib,prob)]:
     if part=='updating' and mode=='partial':continue
     m=flag[j];gr.append(dict(tag=tag,method=mode,part=part,group=group,n=m.sum(),events=y[j][m].sum(),observed=y[j][m].mean(),predicted=pp[m].mean(),oe=y[j][m].sum()/pp[m].sum()))
 save(rows,'subgroup_update');save(gr,'subgroup_drift');save(co,'update_coefficients')
 ci=boot(y[ib],store,[(k+'_partial',k+'_locked') for k in labels]);save(ci,'subgroup_update_intervals')
 print(pd.DataFrame(gr).query("tag in ['Long_stage','Nine_renal'] and group!='known0'").round(5).to_string(index=False))
 # Clinical utility is also reported on 3 OOF predictions per development patient, averaged per patient.
 out=[]
 for name,vv in o.items():
  for rep,pr in enumerate(vv):
   for t in [.05,.1,.15]:
    out.append(dict(tag=name,rep=rep,**ev.effects(y[tr],pr,t)))
 save(out,'development_utility')
if __name__=='__main__':run()
