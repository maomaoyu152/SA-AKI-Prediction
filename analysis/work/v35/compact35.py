from core35 import *
import lightgbm as lgb,trees
from sklearn.metrics import roc_auc_score
import time,subprocess,concurrent.futures
trees.P=oldP
def design():
 x,feat=trees.space(d)['Dynamic']
 keep=np.asarray(['_m_' not in k for k in feat]); x=x[:,keep].astype(float);feat=np.array(feat)[keep].tolist()
 first=[k[6:] for k in feat if k.startswith('First_')]
 sta=feat[:8]; assert len(first)==29 and len(feat)==298 and set(sta)==set('age male dm hf ht ckd cirrhosis bmi'.split())
 f2=sta+[s+'_'+k for s in ['First','Last','Change'] for k in first]
 f3=sta+['Last_'+k for k in first]+['Change_'+k for k in ['l_SCr','l_BUN','v_MAP','l_lactate']]
 f4=sta+['Last_'+k for k in ['v_HR','v_MAP','v_RR','v_SpO2','l_SCr','l_BUN','l_K','l_HCO3','l_lactate','l_PLT']]
 return x,feat,{'M0F':feat,'M1':feat,'M1b':feat,'M2':f2,'M3':f3,'M4':f4,'M3direct':f3,'M4direct':f4}
def run(tag):
 x,feat,sets=design();sel=sets[tag];q=x[:,[feat.index(k) for k in sel]]
 method='logit' if tag.endswith('direct') else 'renal'
 if method=='logit':q=np.column_stack([q,c.renal.to_numpy(float)])
 leaf,depth,minimum,L2=(7,3,100,5) if tag=='M0F' else (5,3,250,20) if tag=='M1b' else (4,2,200,10)
 kw=trees.kw('reg');kw.update(num_leaves=leaf,max_depth=depth,min_data_in_leaf=minimum,lambda_l2=L2,num_threads=1)
 qdir=V/'candidates'/tag;qdir.mkdir(exist_ok=True,parents=True)
 def train(a,b):
  fill=np.nan_to_num(np.nanmedian(q[a],axis=0),nan=0.)
  xa=np.where(np.isfinite(q[a]),q[a],fill)
  xb=np.where(np.isfinite(q[b]),q[b],fill)
  model=lgb.train(kw,lgb.Dataset(xa,label=y[a].astype(int)),num_boost_round=144)
  return model,model.predict(xb,num_threads=1),fill
 rows=[];time0=time.time()
 for k,i,j in fulljobs+[jobs[0]]:
  oof=np.full(len(y),np.nan)
  for a,b in fold33.inner(i,y):
   assert np.isin(np.r_[a,b],i).all() and np.isnan(oof[b]).all() and not np.intersect1d(a,b).size
   oof[b]=train(a,b)[1]
  assert np.isfinite(oof[i]).all() and np.isnan(oof[j]).all()
  m,p,fill=train(i,j);a=m.predict(np.where(np.isfinite(q[i]),q[i],fill),num_threads=1)
  meta=c.fitted(i,oof[i],method)
  trp=c.apply(meta,i,a);pp=c.apply(meta,j,p)
  m.save_model(str(qdir/(k+'.txt')))
  np.savez(qdir/(k+'.npz'),fill0=fill,it=i,io=j,train=trp,pred=pp,raw=p,oof=oof[i],b=meta[1],**meta[2])
  m2=lgb.Booster(model_file=str(qdir/(k+'.txt')))
  tmp=m2.predict(np.where(np.isfinite(q[j]),q[j],fill),num_threads=1)
  assert np.allclose(tmp,p,rtol=0,atol=1e-10)
  s=ev.stats(y[j],pp);f=roc_auc_score(y[i],trp)
  rows.append(dict(tag=tag,job=k,fit_auc=f,gap=f-s['auc'],**s))
 save(rows,'s3_run_'+tag)
 print(tag,'completed',round(time.time()-time0,1))
def combine():
 from scipy.stats import rankdata
 x,feat,sets=design()
 def readorig(key):
  r=pd.read_csv(A/f'tables/metrics_{key}.csv').query("tag=='Dyn_renal'").copy()
  r['tag']='M0'
  return r.drop(columns=['fit_brier','model','method'])
 rows=[readorig('full'),readorig('late')]
 for tag in sets:
  f=T/f's3_run_{tag}.csv'
  data=pd.read_csv(f)
  for k,i,j in fulljobs+[jobs[0]]:
   st=data[data.job==k].iloc[0]
   with np.load(V/'candidates'/tag/(k+'.npz')) as h:
    assert np.array_equal(h['io'],j) and np.array_equal(h['it'],i)
    p=h['pred'];ne=y[j].sum();a=(rankdata(p)@y[j]-ne*(ne+1)/2)/ne/(len(j)-ne)
    assert abs(a-st.auc)<1e-10 and abs(((p-y[j])**2).mean()-st.brier)<1e-10
    assert abs(y[j].sum()/p.sum()-st.oe)<1e-9
  rows.append(data)
 df=pd.concat(rows,ignore_index=True)
 assert len(df)==9*16 and not df.duplicated(['job','tag']).any()
 df['sample']=np.where(df.job=='main','late','full')
 save(df,'s3_folds')
 g=df.groupby(['sample','tag'])[['fit_auc','auc','gap','ap','brier','logloss','oe','slope','cap20']].mean().reset_index()
 g['tree_features']=g.tag.map({t:len(v)+(10 if t.endswith('direct') else 0) for t,v in {**sets,'M0':feat}.items()})
 g['extension']=g.tag.map(lambda t:0 if t.endswith('direct') else 10)
 save(g,'s3_compare')
 save([dict(tag=t,level=lev,feature=k) for t,sel in {**sets,'M0':feat}.items() for lev,fs in [('tree',sel),('tree' if t.endswith('direct') else 'second',list(c.renal.columns))] for k in fs],'s3_features')
 # Rebuild local training evidence for this new run only, matching qc35's model inventory.
 weights=sorted([*(V/'candidates').glob('*/*.*'),*(A/'private/fit').rglob('*.npz'),*(A/'private/fit').rglob('*.txt'),*A.glob('private/map_*.npz'),*(oldP/'treefit/main_NoTxDynamic').glob('*.*')])
 for ext in ('npz','txt'):assert len(list((V/'candidates').glob('*/*.'+ext)))==128
 (V/'models_lock.json').write_text(json.dumps({str(f.relative_to(R.parent)):sha(f) for f in weights}),'utf8')
 print(g.round(5).to_string(index=False))
if __name__=='__main__':
 if len(sys.argv)>1:
  if sys.argv[1]=='combine':combine()
  else:run(sys.argv[1])
 else:
  names=list(design()[2])
  def call(n):subprocess.run([sys.executable,'-u','-B',str(R/'compact35.py'),n],check=True)
  with concurrent.futures.ThreadPoolExecutor(4) as th:list(th.map(call,names))
  combine()
