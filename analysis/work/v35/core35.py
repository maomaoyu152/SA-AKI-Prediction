from pathlib import Path
import os,sys,json,hashlib
R=Path(__file__).resolve().parent
A=R.parent/'nt34'; T=R/'tables'; V=R/'private'; G=R/'figures'
for p in [T,V,G]:p.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(A))
import cal34 as c
from cal34 import d,y,jobs,allidx,tr,te,np,pd,ev,fold33,oldP
os.chdir(R)
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_V35/MIMIC31');tmp.mkdir(exist_ok=True,parents=True)
os.environ['TMP']=os.environ['TEMP']=str(tmp)
fulljobs=[(k,i,j) for k,i,j in jobs if k[0]=='u']
tags=['Dyn_renal','Nine_renal','Stat_renal','Simple','Standard_renal','Perm_renal','Dyn_logit','Nine_logit']
def save(rows,name):
 df=pd.DataFrame(rows)
 assert len(df)>0 and not set(df.columns)&set('rid subject_id subject stay_id hadm_id charttime intime'.split())
 df.to_csv(T/(name+'.csv'),index=False,encoding='utf-8-sig')
 return df
def pred(key):
 with np.load(A/'private'/('oof_full.npz' if key=='full' else 'pred_late.npz')) as h:
  return {tag:np.atleast_2d(h[tag]) for tag in tags}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 coh=pd.read_parquet(oldP/'cohort.parquet')
 assert all(np.array_equal(d[a],coh[a]) for a in ['stay_id','subject_id','y'])
 assert d.subject_id.is_unique and len(d)==8640 and y.sum()==609
 assert ((coh.e-coh.t).dt.total_seconds()==18*3600).all()
 t=(coh.evtime-coh.t).dt.total_seconds()
 assert np.array_equal(t.notna(),y==1) and t.min()>0 and t.max()<=64800
 clocks=pd.read_csv(A/'private/clocks34.csv')
 assert (clocks.available_end<=0).all() and np.array_equal(pd.to_numeric(clocks.event,errors='coerce').fillna(-1),t.fillna(-1).astype(int))
 allroles=[];rows=[];seen=np.zeros((3,len(y)),int)
 for k,i,j in jobs:
  assert not np.intersect1d(d.subject_id.iloc[i],d.subject_id.iloc[j]).size
  if k.startswith('u'):seen[int(k[1]),j]+=1
  if k=='main':assert len(i)==4922 and len(j)==3069 and sum(y[i])==293 and sum(y[j])==273 and d.hi.iloc[i].max()<2017<=d.lo.iloc[j].min()
  bset=[]
  for a,b in fold33.inner(i,y):
   assert np.intersect1d(a,b).size==0 and np.array_equal(np.sort(np.r_[a,b]),i)
   bset.extend(b.tolist())
  assert np.array_equal(np.sort(bset),i)
  for part,idx in [('train',i),('test',j)]:
   allroles.extend((k,int(q)+1,part) for q in idx)
   rows.append(dict(job=k,part=part,n=len(idx),events=sum(y[idx])))
 assert (seen==1).all()
 save(rows,'s1_roles')
 pd.DataFrame(allroles,columns=['fold','subject','part']).to_csv(V/'roles.csv',index=False)
 clocks.to_csv(V/'clocks.csv',index=False)
 fs=[R/'plan.md',oldP/'cohort.parquet',oldP/'features.csv',oldP/'seq.npz',A/'private/renal.parquet',A/'private/oof_full.npz',A/'private/oof_dev.npz',A/'private/pred_late.npz',A/'cal34.py',A/'learn34.py',*list((R.parent/'s9c/v33').glob('*.py'))]
 (V/'locked.json').write_text(json.dumps({str(p.relative_to(R.parent)):sha(p) for p in fs}),encoding='utf8')
 print('stage1:',len(coh),int(y.sum()),t.min(),t.max(),len(allroles),len(fs),'bound inputs',len(fulljobs))
 print(coh.columns.tolist())
