from pathlib import Path
import sys,os,json,hashlib,time
R=Path(__file__).resolve().parent; H=R.parent/'v35'; A=R.parent/'nt34'; T=R/'tables'; V=R/'private'; G=R/'figures'
for f in [V,T,G]:f.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(H))
from compact35 import design,trees,lgb,c,ev,d,y,tr,te,np,pd,oldP,allidx,fulljobs,fold33,jobs,sha
os.chdir(R)
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_V36/MIMIC31');tmp.mkdir(exist_ok=True,parents=True);os.environ['TMP']=os.environ['TEMP']=str(tmp)
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
co=pd.read_parquet(oldP/'cohort.parquet')
assert np.array_equal(co.stay_id,d.stay_id) and np.array_equal(co.y,y) and co.subject_id.is_unique
unit=co.unit.where(co.unit.isin(['Cardiac','Medical','Mixed']),'SurgOther').values
uj=sorted(np.unique(unit))
ijobs=[('unit_'+u,np.where(unit!=u)[0],np.where(unit==u)[0]) for u in uj]
xjobs=[('cross_'+u,tr[unit[tr]!=u],te[unit[te]==u]) for u in uj]
tjobs=[('forward14',np.where((co.hi<2014)&(co.lo<=co.hi))[0],np.where((co.lo>=2014)&(co.hi<=2016))[0]),('forward17',tr,te[co.hi.iloc[te].values<=2019]),('forward20',np.where(co.hi<=2019)[0],te[co.lo.iloc[te].values>=2020])]
grid=fulljobs+[jobs[0]]+ijobs+xjobs+[tjobs[0],tjobs[2]]
def save(a,name):
 df=pd.DataFrame(a)
 assert len(df) and not set(df)&set('subject_id hadm_id stay_id rid intime deathtime charttime'.split())
 df.to_csv(T/(name+'.csv'),encoding='utf-8-sig',index=False)
 return df
def hold(n,k):
 with np.load(H/'private/candidates'/n/(k+'.npz')) as h:return h['pred'].copy()
def build():
 x,f,sets=design()
 raw=pd.DataFrame(x,columns=f)
 z=c.renal.copy()
 q=pd.concat([raw[sets['M3']],z],axis=1)
 assert q.shape==(8640,51) and q.columns.is_unique
 renal=['Last_l_SCr','Change_l_SCr',*z.columns]
 c3=['Last_l_SCr','logbase','logratio']
 bins=['stage','unseen','delta_missing','delay','freq','hist','first']
 return dict(Direct=q,LinearExt=q.iloc[:,:41],WideExt=raw,WideDirect=pd.concat([raw,z],axis=1),
   Basic41=q.iloc[:,:41],NoCr=q.drop(columns=renal),Renal12=q[renal],Triad=q[c3],NoRefRatio=q.drop(columns=['logbase','logratio','hist','first','stage']),
   NoFlags=q.drop(columns=bins),NoRatio=q.drop(columns='logratio'),NoChange=q.drop(columns=[k for k in q if k.startswith('Change_')]),
   NoComorbBMI=q.drop(columns=['bmi','dm','ht','hf','ckd','cirrhosis']),NoLatestICU=q.drop(columns=['Last_l_SCr','Change_l_SCr']),NoStage=q.drop(columns=['stage']),
   NoRef=q.drop(columns=['logbase']),NoPairs=q.drop(columns=['Last_l_SCr','Change_l_SCr','logratio','delta','stage']),
   NoDetect=q.drop(columns=['unseen','delta_missing','delay','freq','first','hist']))
if __name__=='__main__':
 a=build()
 assert list(a['Direct'])==pd.read_csv(H/'tables/s3_features.csv').query("tag=='M3direct'").feature.tolist()
 assert set(a['Direct'])==set(a['LinearExt'])|set(c.renal)
 bound=json.loads((H/'private/locked.json').read_text('utf8'))
 assert all(sha(R.parent/k)==v for k,v in bound.items())
 h=json.loads((H/'private/models_lock.json').read_text('utf8'))
 assert all(sha(R.parent/k)==v for k,v in h.items() if 'candidates' in k)
 rs=[];roles=[]
 for k,i,j in grid+[tjobs[1]]:
  assert not np.intersect1d(i,j).size and not np.intersect1d(co.subject_id.iloc[i],co.subject_id.iloc[j]).size
  if k.startswith(('cross','unit')):assert not np.intersect1d(unit[i],unit[j]).size
  if k.startswith(('cross','forward','main')): assert co.hi.iloc[i].max()<co.lo.iloc[j].min()
  for p,v in [('train',i),('test',j)]:
   roles.extend((k,int(e)+1,p) for e in v)
   rs.append(dict(split=k,part=p,n=len(v),events=sum(y[v])))
 for sel,target in [(ijobs,allidx),(xjobs,te)]:
  assert np.array_equal(np.sort(np.concatenate([j for k,i,j in sel])),target)
 save(rs,'splits36')
 pd.DataFrame(roles,columns=['fold','subject','part']).to_csv(V/'roles.csv',index=False)
 save([dict(variant=t,inputs=len(a[t].columns),features=' '.join(a[t].columns)) for t in a],'variants36')
 print(len(roles),len(grid),co.groupby(['era','unit']).y.size().sum(),len(a))
 print(pd.DataFrame(rs).tail(22).to_string(index=False))
 (V/'bound.json').write_text(json.dumps({str(p.relative_to(R.parent)):sha(p) for p in [R/'plan36.md',H/'private/locked.json',H/'private/models_lock.json',A/'kidney34.py']}),'utf8')
