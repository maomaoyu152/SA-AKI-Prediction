"""Frozen V3.3 tree and ridge LR development. Run from work/ with python -B v33/trees.py.
No outer event labels are scored. OOF means raw probabilities on the inner held-out folds
for a configuration selected on the same inner folds. Four* uses a separate calibration split.
"""
from fold33 import *
import models as m
import lightgbm as lgb
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import time
ROOT=P/'treefit'
CORE='age male ckd dm hf l_SCr l_BUN l_K l_HCO3 l_lactate v_MAP v_HR v_RR m_pressor'.split()
ROUNDS=(32,64,96,144,200)
PENALTY=(.1,1.,10.)
CFG={'old':(15,-1,25,1.),'small':(4,2,200,10.),'reg':(7,3,100,5.)}
def space(d):
 c=m.Cohort.__new__(m.Cohort)
 c.s=d[m.STATIC].to_numpy('f')
 with np.load(P/'seq.npz',allow_pickle=False) as r:
  assert np.array_equal(r['rid'].astype(str),d.rid.astype(str).values)
  names=r['names'].astype(str).tolist()
  dy,n=m.Cohort.dyn(c,r['x'].astype('f'),r['first'].astype('f'),r['counts'].astype('f'),names)
 assert len(n)==358 and len(set(n))==358 and not np.isinf(dy).any()
 def sub(stem,variables=None):
  variables=variables or m.STATIC+names
  lab=[nm for nm in m.STATIC if nm in variables]+[t+'_'+nm for t in stem.split() for nm in names if nm in variables]
  return dy[:,[n.index(i) for i in lab]],lab
 first=sub('First')
 full=(dy,n)
 return {'Static':first,'OldS':first,'FourS':first,'LR':first,'Dynamic':full,'OldD':full,'FourD':full,
  'D1':sub('First Last'),'D2':sub('First Last Change'),'D3':sub('First Min Max Slope'),
  'Core':sub('First',CORE),'D4':sub('First Last Min Max Mean SD Change Slope Count Hours',CORE),
  'NoTxStatic':sub('First',m.STATIC+[i for i in names if not i.startswith('m_')])}
def kw(cfg):
 l,h,size,L2=CFG[cfg]
 return dict(objective='binary',metric='binary_logloss',learning_rate=.04,num_leaves=l,max_depth=h,
        min_data_in_leaf=size,feature_fraction=1.,lambda_l2=L2,verbosity=-1,deterministic=True,
        force_col_wise=True,seed=3101,num_threads=2,max_bin=127)
def transform(x,prep):
 z=np.where(np.isfinite(x),x,prep['fill'])
 if 'mu' in prep:z=(z.astype(float)-prep['mu'])/prep['sd']
 return z
def fitprep(x,lr):
 fill=np.nan_to_num(m.safe_mean(x,'median'),nan=0)
 p={'fill':fill}
 if lr:
  z=transform(x,p).astype(float)
  sd=z.std(0)
  p.update(mu=z.mean(0),sd=np.where(sd<1e-6,1.,sd))
 return p
def fitlr(x,y,C):
 a=LogisticRegression(C=C,max_iter=1500,tol=1e-7,solver='lbfgs').fit(x,y.astype(int))
 assert a.n_iter_[0]<1500
 return a
def encode(path,folder,mol,prep,feat,train,valid,turn):
 if isinstance(mol,LogisticRegression):
  prep={**prep,'coef':mol.coef_[0],'intercept':mol.intercept_[0],'C':mol.C}
 else:
  mol.save_model(str(folder/(path+'.txt')),num_iteration=int(turn))
 np.savez(folder/(path+'.npz'),**prep,features=feat,it=train,iv=valid,chosen=turn)
def predict(model,z,r):
 if isinstance(model,LogisticRegression):return model.predict_proba(z)[:,1]
 return model.predict(z,num_iteration=int(r),num_threads=2)
def replay(folder,path,x,feat,ix):
 with np.load(folder/(path+'.npz'),allow_pickle=False) as p:
  assert np.array_equal(p['features'],feat)
  z=transform(x[ix],p)
  if 'coef' in p:return expit(z@p['coef']+p['intercept'])
  return lgb.Booster(model_file=str(folder/(path+'.txt'))).predict(z,num_threads=2)
def task(job,name,x,feat,y,i,j):
 folder=ROOT/f'{job}_{name}';folder.mkdir(exist_ok=True,parents=True)
 lr=name=='LR';legacy=name.startswith('Four')
 flags=['lr'] if lr else ['old'] if legacy or name.startswith('Old') else ['small','reg']
 if legacy:
  tr,tune,iv,conf=four(i,y)
  splits=[(tr,tune)]
 else:
  tr=i;iv=i
  splits=list(inner(i,y))
  assert np.array_equal(np.sort(np.concatenate([b for a,b in splits])),np.sort(i))
 assert not np.intersect1d(i,j).size
 candidates={};hist=[];bank={}
 for k,(a,b) in enumerate(splits):
  assert not np.intersect1d(a,b).size and np.isin(np.r_[a,b],i).all()
  p=fitprep(x[a],lr)
  xa=transform(x[a],p);xb=transform(x[b],p)
  ya=y[a].astype(int);yb=y[b].astype(int)
  for f in flags:
   if lr:
    loss={}
    for r in PENALTY:
     model=fitlr(xa,ya,r)
     bank[k,f,r]=(model,p)
     loss[r]=log_loss(yb,predict(model,xb,r))
   else:
    train=lgb.Dataset(xa,label=ya)
    valid=lgb.Dataset(xb,label=yb,reference=train)
    rec={};cb=[lgb.record_evaluation(rec)]
    if legacy:cb.append(lgb.early_stopping(25,first_metric_only=True,verbose=False))
    model=lgb.train(kw(f),train,num_boost_round=300 if legacy else max(ROUNDS),valid_sets=[valid],valid_names=['internal'],callbacks=cb)
    seq=rec['internal']['binary_logloss']
    turns=range(1,len(seq)+1) if legacy else ROUNDS
    loss={r:seq[r-1] for r in turns}
    bank[k,f,None]=(model,p)
   for r,v in loss.items():
    candidates.setdefault((f,r),[]).append(v)
    hist.append(dict(job=job,model=name,fold=k,config=f,turn_or_C=r,loss=v))
 scores={key:np.mean(vals) for key,vals in candidates.items()}
 assert all(len(vals)==len(splits) for vals in candidates.values()) and np.isfinite(list(scores.values())).all()
 f,r=min(scores,key=scores.get)
 for h in hist:
  key=h['config'],h['turn_or_C']
  h['mean_loss']=scores[key];h['selected']=int(key==(f,r))
 if legacy:
  model,p=bank[0,f,None];assert int(model.best_iteration)==r
  ov=predict(model,transform(x[iv],p),r)
 else:
  sparse=np.full(len(y),np.nan)
  for k,(a,b) in enumerate(splits):
   model,p=bank[k,f,r if lr else None]
   sparse[b]=predict(model,transform(x[b],p),r)
   assert abs(log_loss(y[b],sparse[b])-candidates[f,r][k])<1e-7
   encode(f'in{k}',folder,model,p,feat,a,b,r)
  ov=sparse[i]
  p=fitprep(x[i],lr)
  xi=transform(x[i],p)
  model=fitlr(xi,y[i],r) if lr else lgb.train(kw(f),lgb.Dataset(xi,label=y[i].astype(int)),num_boost_round=r)
 encode('final',folder,model,p,feat,tr,iv,r)
 pred=predict(model,transform(x[j],p),r)
 onfit=predict(model,transform(x[tr],p),r)
 vals=dict(it=tr,iv=iv,io=j,fit=onfit,oof=ov,pred=pred)
 assert all(len(vals[a])==len(vals[b]) and np.all((vals[a]>0)&(vals[a]<1)) for a,b in [('fit','it'),('oof','iv'),('pred','io')])
 path=P/f'tree_{job}_{name}.npz'
 np.savez(path.with_suffix('.tmp.npz'),**vals)
 path.with_suffix('.tmp.npz').replace(path)
 row=dict(job=job,model=name,nfeat=len(feat),config=f,turn_or_C=r,inner_loss=scores[f,r],
          ntrain=len(tr),ncal=len(iv),neval=len(j))
 return hist,row
def main():
 d=load();xs=space(d);y=d.y.values;sel=[];hist=[];qc=[]
 start=time.time()
 save([dict(model=key,feature_order=k,feature=n) for key,(x,feat) in xs.items() for k,n in enumerate(feat)],'tree_features')
 for job,i,j in jobs(d):
  for name,(x,feat) in xs.items():
   record,row=task(job,name,x,feat,y,i,j)
   hist.extend(record);sel.append(row)
  print(job,len(sel),round(time.time()-start,1),flush=True)
 selection=save(sel,'tree_selection')
 history=save(hist,'tree_history')
 assert len(sel)==17*len(xs)
 # Replay selected model files directly against stored raw predictions, without outcome labels.
 for job,i,j in jobs(d):
  for name,(x,feat) in xs.items():
   tag=job+'_'+name
   path=ROOT/tag
   with np.load(P/('tree_'+tag+'.npz')) as z:
    if name.startswith('Four'):
     it,tune,iv,conf=four(i,y)
     vv=replay(path,'final',x,feat,iv)
    else:
     it=iv=i
     v=np.full(len(y),np.nan)
     for k,(a,b) in enumerate(inner(i,y)):v[b]=replay(path,f'in{k}',x,feat,b)
     vv=v[i]
    assert all(np.array_equal(z[a],b) for a,b in [('it',it),('iv',iv),('io',j)])
    err=max(np.abs(vv-z['oof']).max(),np.abs(replay(path,'final',x,feat,j)-z['pred']).max(),np.abs(replay(path,'final',x,feat,it)-z['fit']).max())
    assert err<1e-10
    qc.append((tag,0,float(err),9,1))
 h=history.groupby(['job','model','config','turn_or_C']).loss.mean().groupby(level=[0,1]).min()
 assert np.allclose(h,selection.set_index(['job','model']).sort_index().inner_loss,atol=1e-12,rtol=0)
 check('trees',qc,['trees.py','train.md','fold33.py','tables/tree_selection.csv','tables/tree_history.csv','tables/tree_features.csv'],len(xs)*17)
 print('Runtime',round(time.time()-start,1))
if __name__=='__main__':main()
