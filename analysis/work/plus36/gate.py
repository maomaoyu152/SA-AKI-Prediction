from pathlib import Path
import sys,json,hashlib,zipfile,os
R=Path(__file__).resolve().parent;W=R.parent
sys.path.insert(0,str(W/'v36'))
from base36 import co,c,d,y,tr,te,pd,np,hold,fulljobs,jobs,build
def masks():
 z=c.z
 high=(z['last'].values>=4)|(z['last'].values+1e-8>=2*z.base.values)
 one=z.visible1.eq(1).values; none=z.no_pre.eq(1).values
 return dict(H=~high,H0=~high&~one,V0=~high&~one&~none)
if __name__=='__main__':
 for f in ['locked','models_lock']:
  lock=json.loads((W/f'v35/private/{f}.json').read_text())
  for path,v in lock.items():
   if f=='models_lock' and 'candidates' not in path:continue
   assert hashlib.sha256((W/path).read_bytes()).hexdigest()==v,path
  print(f,len(lock))
 assert all(np.array_equal(d[a],co[a]) for a in ['subject_id','stay_id','rid','y'])
 assert (co.crtime.notna()|co.kt.notna()).equals(co.y.eq(1))
 for m in [co.crtime,co.kt,co.evtime]:
  ok=m.notna();assert (m[ok]>co.t[ok]).all() and (m[ok]<=co.e[ok]).all()
  for v in (co.deathtime,co.dischtime):assert ((m<=v)|~ok|v.isna()).all()
 assert co.subject_id.is_unique and (co.hi.iloc[tr].max()<co.lo.iloc[te].min())
 for k,i,j in fulljobs+[jobs[0]]:
  with np.load(c.path(k,'Nine')) as h,np.load(W/'v35/private/candidates/M3direct'/f'{k}.npz') as p:
   for a,b in [('io',j),('it',i)]:assert np.array_equal(p[a],b) and np.array_equal(h[a],b)
   assert len(np.intersect1d(co.subject_id.iloc[i],co.subject_id.iloc[j]))==0
   assert np.allclose(h['seedpred'].mean(0),h['pred'])
 assert build()['Direct'].shape==(8640,51)
 with np.load(W/'v36/private/flags.npz') as h:assert np.array_equal(~h['high_now'],masks()['H'])
 for k,m in masks().items():
  print(k,[(m[j].sum(),y[j][m[j]].sum()) for j in [tr,te]])
  assert not (co.knownstage[m]>=2).any()
  if k!='H':assert not (co.knownstage[m]==1).any()
 print('age/label',co.y.sum(),co.evtime.notna().sum(),co.subject_id.nunique())
 if len(sys.argv)>1:
  with zipfile.ZipFile(sys.argv[1]) as z:
   for n in z.namelist():
    if n.endswith(('.md','.py','.csv')):assert z.read(n)==(W/'v36'/n.removeprefix('code/')).read_bytes(),n
  print('archive OK')
