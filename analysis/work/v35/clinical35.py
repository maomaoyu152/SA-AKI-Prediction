"""Prespecified illustrative cutpoints. No optimization using outcomes."""
from candidate35 import *
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def diagnostic(ar,Y):
 # Restricted cubic spline on logit risk, 4 fixed-frequency knots. Patient-cluster sandwich.
 nr,n=ar.shape;x=logit(ar.flatten());yy=np.tile(Y,nr)
 k=np.quantile(x,[.05,.35,.65,.95])
 def design(x):
  dt=lambda t:(np.maximum(x-t,0.)**3-np.maximum(x-k[-1],0.)**3)/(k[-1]-t)
  return np.column_stack([np.ones(len(x)),x,dt(k[0])-dt(k[2]),dt(k[1])-dt(k[2])])
 a=design(x);b=np.array([0.,1.,0.,0.])
 for _ in range(40):
  q=expit(a@b);e=yy-q;h=(a.T*(q*(1-q)))@a
  if np.max(np.abs(a.T@e))<1e-6:break
  b+=np.linalg.solve(h,a.T@e)
 else:raise ValueError('cal curve')
 u=(a*e[:,None]).reshape(nr,n,4).sum(0)
 ih=np.linalg.inv(h)
 cov=ih@u.T@u@ih.T*n/(n-1)
 p=np.linspace(*np.quantile(ar,[.005,.995]),220);z=design(logit(p))
 eta=z@b;se=np.sqrt(np.sum((z@cov)*z,1))
 return pd.DataFrame(dict(risk=p,estimate=expit(eta),lower=expit(eta-1.96*se),upper=expit(eta+1.96*se))),np.mean(abs(q-ar.flatten()))
def run(sample):
 ix=allidx if sample=='full' else te;Y=y[ix];n=len(ix);pr=pred(sample)
 names=['Dyn_renal','Nine_renal','Simple','Stat_renal','Standard_renal','M3direct']
 pr['M3direct']=cand(sample,'M3direct')
 dca=[];caps=[];risk=[];curves=[];ic=[];points=[];classif=[];repout=[]
 for tag in names:
  ar=pr[tag];grid,ici=diagnostic(ar,Y);grid['tag']=tag
  curves.append(grid);ic.append(dict(tag=tag,ici=ici))
  for r,p in enumerate(ar):
   h=dict(tag=tag,rep=r)
   repout.append(dict(**h,**ev.stats(Y,p)))
   for t in np.arange(1,31)/100:
    flag=p>=t;tp=Y[flag].sum();fp=flag.sum()-tp;fn=Y.sum()-tp;tn=n-Y.sum()-fp
    db=dict(**h,threshold=t,tp=tp,fp=fp,fn=fn,tn=tn,alerts=tp+fp,sens=tp/(tp+fn),spec=tn/(tn+fp),ppv=tp/(tp+fp),npv=tn/(tn+fn),f1=2*tp/(2*tp+fp+fn),nb=(tp-fp*t/(1-t))/n,all_nb=(Y.mean()-t)/(1-t),none_nb=0)
    assert abs(db['nb']-ev.effects(Y,p,t)['nb'])<1e-11
    dca.append(db)
    if t in (.05,.10,.15):
     assert np.array_equal(confusion_matrix(Y,flag).ravel(),[tn,fp,fn,tp])
     classif.append(db)
   for rate in np.arange(5,31,5)/100:
    hit,ppv,num=ev.cap(Y,p,rate);tp=hit*Y.sum()
    v=np.partition(p,-num)[-num];w=np.where(p>v,1.,np.where(p==v,(num-sum(p>v))/sum(p==v),0.))
    assert abs(tp-w@Y)<1.e-7 and abs(ppv-tp/num)<1.e-7
    caps.append(dict(**h,fraction=rate,review=num,tp=tp,fp=num-tp,miss=Y.sum()-tp,sensitivity=hit,ppv=ppv,nne=num/tp))
   group=np.digitize(p,[.05,.15]);ne=(Y[group==0]).mean()
   for j,s in enumerate(['low','middle','high']):
    m=group==j
    risk.append(dict(**h,group=s,n=m.sum(),events=sum(Y[m]),observed=Y[m].mean(),predicted=p[m].mean(),rr_to_low=Y[m].mean()/ne))
  for u,v in [(0,.02),(.02,.05),(.05,.10),(.10,.15),(.15,.25),(.25,.4),(.4,1.0)]:
   m=(ar>=u)&(ar<v)
   if m.any():points.append(dict(tag=tag,lo=u,hi=v,mean_count=m.sum()/len(ar),predicted=ar[m].mean(),observed=np.broadcast_to(Y,ar.shape)[m].mean()))
 def export(vals,by,name):
  df=pd.DataFrame(vals);out=df.drop(columns='rep').groupby(['tag',by],sort=False).mean().reset_index()
  save(out,'s6_'+sample+'_'+name);return out
 save(repout,'s6_'+sample+'_pooled_per_repeat');save(pd.concat(curves),'s6_'+sample+'_smooth');save(points,'s6_'+sample+'_bins')
 save(ic,'s6_'+sample+'_ici')
 dc=export(dca,'threshold','dca')
 save(classif,'s6_'+sample+'_thresholds_per_repeat')
 ra=export(risk,'group','risk')
 assert np.allclose(ra.groupby('tag').n.sum(),n) and np.allclose(ra.groupby('tag').events.sum(),sum(Y))
 ca=export(caps,'fraction','capacity')
 print(sample,ca.query("tag in ['M3direct','Dyn_renal','Nine_renal'] and fraction==0.2").round(4).to_string(index=False))
 return pr,Y,dc,pd.concat(curves)
if __name__=='__main__':
 for s in ['full','late']:run(s)
