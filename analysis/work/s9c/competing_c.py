from pathlib import Path
import sys,os,time,json
os.chdir(Path(__file__).resolve().parent)
r=Path('../v331')
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_S9C_8640/MIMIC31')
tmp.mkdir(exist_ok=True,parents=True)
os.environ['TMP']=os.environ['TEMP']=str(tmp)
sys.path.insert(0,'v33')

from base33 import *
d=pd.read_parquet(P/'cohort.parquet')
mask=pd.read_parquet(P/'mask.parquet')
# First hospital-recorded severe event versus death before event and live discharge.
# Last creatinine applies only to non-death negatives in the observation sensitivity.
def cumulative(x,rule):
 y=x.y.to_numpy()
 death=x.death24&(x.y==0)
 disch=~x.death24&(x.y==0)&(x.dischtime<x.e)
 stop=x.e.copy();stop[death]=x.deathtime[death];stop[disch]=x.dischtime[disch];stop[x.y==1]=x.evtime[x.y==1]
 if rule=='last_lab':
  neg=~x.death24&x.y.eq(0)
  disch=disch&x.lastfollow.eq(x.dischtime)
  stop[neg]=x.lastfollow[neg]
 assert stop.notna().all() and (stop>x.t).all() and (stop<=x.e).all()
 z=pd.DataFrame(dict(s=(stop-x.t).dt.total_seconds(),aki=y,death=death.astype(int),disch=disch.astype(int),n=1))
 q=z.groupby('s').sum().sort_index()
 risk=len(x)-q.n.cumsum()+q.n
 assert ((q.aki+q.death+q.disch)<=risk).all()
 h=q[['aki','death','disch']].div(risk,axis=0)
 s=(1.-h.sum(axis=1)).cumprod()
 cif=h.mul(s.shift(1,fill_value=1.),axis=0).cumsum()
 assert np.allclose(cif.sum(axis=1)+s,1)
 assert rule!='recorded' or np.isclose(cif.aki.iloc[-1],x.y.mean())
 out=[]
 for h0 in [6,12,18]:
  t=h0*3600;vals=cif[cif.index<=t].iloc[-1]
  at=(z.s>=t).sum()
  out.append(dict(rule=rule,afterT=h0,initial=len(x),at_risk=at,aki=vals.aki,death=vals.death,live_exit=vals.disch,n_censored_before=int(((z.s<t)&(z.aki+z.death+z.disch==0)).sum())))
 return out
rows=[]
for k,flag in {'full':mask['all'],'dated':d.step.eq('separated'),'dev':d.era.eq('dev'),'late':d.era.eq('test')}.items():
 for rule in ['recorded','last_lab']:
  rows.extend([dict(sample=k,**r) for r in cumulative(d[flag],rule)])
a=pd.DataFrame(rows);a.to_csv(S/'competing.csv',index=False)
print(a.query('afterT==18').round(5).to_string(index=False))
