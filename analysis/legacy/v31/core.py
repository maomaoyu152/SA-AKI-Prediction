import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,'code')
import models as m
import evaluate as ev
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from prepare import P,S,R,Q,save,orig
from pathlib import Path
import json,joblib
def data():
 z=m.Cohort()
 assert all(m.digest(m.P/f)==h for f,h in json.loads((m.P/'model_contract.json').read_text())['input_checksums'].items())
 return enrich(z)
def enrich(z):
 z.X=pd.DataFrame(z.static,columns=z.labels)
 z.keep=z.X[orig].isna().sum(axis=1).le(9).values
 z.Xd=pd.DataFrame(z.dynamic,columns=z.dnames)
 z.odyn=orig[:7]+[f for f in z.dnames[8:] if f.split('_',1)[1] in orig]
 assert len(z.odyn)==237
 return z
def restrict(z,g,i):
 return i[z.keep[i]] if g=='D' else i
def indices(z,g):
 return [restrict(z,g,z.idx[k]) for k in ('fit','tune','cal','conf','test')]
def select(X,it,iv,y):
 a,fill=m.prep_tab(X.values,it)
 j=[t for t,v in enumerate(a[it].T) if max(np.unique(v,return_counts=True)[1])<len(it)*.99]
 corr=np.corrcoef(a[it][:,j].T)
 ok=[]
 for i in range(len(j)):
  if not any(abs(corr[k,i])>=.90 for k in ok):ok.append(i)
 c=[j[k] for k in ok]
 b=a[:,c].astype(float);b=(b-b[it].mean(0))/b[it].std(0)
 score=np.inf;which=c;best=0.
 for p in [.01,.03,.1,.3,1.]:
  l=LogisticRegression(solver='liblinear',intercept_scaling=100,penalty='l1',C=p,random_state=3101,tol=1e-6,max_iter=3000).fit(b[it],y[it])
  assert l.n_iter_.max()<3000
  loss=log_loss(y[iv],l.predict_proba(b[iv])[:,1])
  keep=[c[u] for u in np.flatnonzero(abs(l.coef_[0])>1e-8)]
  if keep and loss<score:which,best,score=keep,p,loss
 return list(X.columns[which]),dict(var=len(j),corr=len(c),lasso=len(which),penalty=best,features='|'.join(X.columns[which]))
def train(z,g,model,it,iv,cols=None,stem=None):
 X=z.Xd if model=='Dynamic' else z.X
 if cols is None:cols=list(X.columns) if g=='A' else (z.odyn if model=='Dynamic' else orig)
 a=X[cols].values
 p,r,h,net,b=m.train_tab(model,a,it,iv,z.y)
 if stem:
  fill=m.prep_tab(a,it)[1]
  joblib.dump((cols,fill,net,b.dtype.str),P/(stem+'.joblib'))
  if model=='LR':
   v=m.prep_tab(a,it)[0][it]
   np.savez(P/(stem+'_scale.npz'),mu=v.mean(0),sd=np.where(v.std(0)<1e-6,1,v.std(0)))
 return p,r,h,net,b
def capacity(y,p):
 n=int(np.ceil(len(y)*.2)); t=np.sort(p)[-n];w=(n-sum(p>t))/sum(p==t)
 tp=y[p>t].sum()+w*y[p==t].sum()
 return tp/y.sum(),tp/n,n
def stats(y,p):
 a=m.metrics(y,p)
 _,s=ev.calib(np.ones((1,len(p))),y,p)
 cap,ppv,n=capacity(y,p)
 return dict(**a,oe=y.sum()/sum(p),slope=s[0],cap20=cap,ppv20=ppv,review_n=n)
def report(z,g,model,p,out,tiers):
 it,iv,cal,conf,te=indices(z,g);y=z.y
 a,b,how=ev.recal(y[cal],p[cal]);r=expit(a+b*logit(ev.clean(p)))
 lower=ev.target_cut(y[cal],r[cal],np.array(.9));upper=np.quantile(r[cal],.80)
 assert lower<=upper
 for group,i in [('native',te),('common',te[z.keep[te]])]:
  for method,f in [('raw',p),('recal',r)]:
   o=dict(scheme=g,model=model,group=group,method=method,fit_auc=m.metrics(y[it],p[it])['auc'],tune_auc=m.metrics(y[iv],p[iv])['auc'],**stats(y[i],f[i]))
   if method=='recal':
    st,hit,q0,q1=ev.conformal(y[conf],f[conf],y[i],f[i],.90)
    o.update(intercept_cal=a,beta_cal=b,cover=hit.mean(),cover0=hit[y[i]==0].mean(),cover1=hit[y[i]==1].mean(),single=np.isin(st,[1,2]).mean(),double=(st==3).mean(),empty=(st==0).mean())
    for label,w in zip(['lower','mid','high'],[f[i]<lower,(f[i]>=lower)&(f[i]<upper),f[i]>=upper]):
     tiers.append(dict(scheme=g,model=model,group=group,tier=label,t1=lower,t2=upper,n=w.sum(),events=int(sum(y[i][w])),pred=f[i][w].sum()))
   out.append(o)
 return r
def rank(z,g,net,b,cols,te,group):
 w=net.predict(b[te],pred_contrib=True,num_threads=2)
 assert np.allclose(w.sum(1),net.predict(b[te],raw_score=True,num_threads=2))
 return pd.DataFrame(dict(scheme=g,group=group,feature=cols,importance=np.abs(w[:,:-1]).mean(0))).sort_values('importance',ascending=False).assign(rank=lambda t:t.importance.rank(ascending=False,method='min'))
def stage2():
 z=data();y=z.y;hist=[];p={};sel=[];imp=[];meta=[]
 old=pd.read_csv('private/pred.csv');assert np.array_equal(old.rid,z.d.rid) and np.array_equal(old.y,y)
 for g in 'ABCD':
  it,iv,_,_,te=indices(z,g)
  cols=orig if g!='A' else list(z.X.columns)
  if g in 'CD':
   cols,info=select(z.X[orig],it,iv,y);sel.append(dict(scheme=g,**info))
  for name in ['LR','Static','Dynamic']:
   tag=g+'_'+name
   if g=='A':
    p[tag]=old[name].values
    if name=='Static':
     net=lgb.Booster(model_file='private/model_Static.txt');b=m.prep_tab(z.X.values,it)[0]
     assert np.allclose(net.predict(b,num_threads=2),p[tag],atol=1e-9)
   elif g=='C' and name=='Dynamic':p[tag]=p['B_Dynamic']
   else:
    p[tag],r,h,net,b=train(z,g,name,it,iv,cols if name!='Dynamic' else None,tag)
    hist.extend(dict(scheme=g,**v) for v in h);meta.append(dict(scheme=g,**r))
   if name=='Static':
    for group,i in [('native',te),('common',te[z.keep[te]])]:imp.append(rank(z,g,net,b,cols,i,group))
 save(hist,'panel_history');save(meta,'panel_fits');save(sel,'selection');save(pd.concat(imp),'panel_shap')
 np.savez(P/'tab_panel.npz',**p)
def assemble():
 z=data();p=dict(np.load(P/'tab_panel.npz'));a=pd.read_csv('private/pred.csv')
 raw=np.load(P/'gru_panel.npz');out=[];tiers=[];pr={}
 for g in 'ABCD':
  p[g+'_GRU']=a.GRU.values if g=='A' else raw['B' if g=='C' else g].mean(0)
  for name in m.LABELS:
   key=g+'_'+name
   pr[key]=report(z,g,name,p[key],out,tiers)
 np.savez(P/'panel.npz',**p);np.savez(P/'panel_cal.npz',**pr)
 save(out,'panel');save(tiers,'panel_tiers')
 print(pd.DataFrame(out).query("group=='native' and method=='recal'")[['scheme','model','n','events','fit_auc','auc','ap','brier','oe','cap20']].round(4).to_string(index=False))
if __name__=='__main__':
 if sys.argv[1]=='tables':stage2()
 elif sys.argv[1]=='assemble':assemble()
