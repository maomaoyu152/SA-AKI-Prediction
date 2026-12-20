from pathlib import Path
import sys,os,time,json
os.chdir(Path(__file__).resolve().parent)
w=Path(os.environ.get('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
r=Path('../v331')
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_S9C_8640/MIMIC31')
tmp.mkdir(exist_ok=True,parents=True)
os.environ['TMP']=os.environ['TEMP']=str(tmp)
sys.path.insert(0,'v33')

for nam in 'code/models code/mapping code/evaluate v31/core v31/prepare v31/gru_time v31/pair v32/engine v32/networks v32/verify v33/base33 v33/fold33 v33/trees v33/neural v33/epochs v33/eval33'.split():
 p=Path(nam+'.py');p.parent.mkdir(exist_ok=True)
 src=(w/p).read_text('utf-8-sig')
 if nam=='v33/fold33':src=src.replace("in ['main','wide']:","in ['main']:")
 if nam=='v33/neural':src=src.replace("kinds={","kinds={'PermDecay':'decay',").replace("if kind=='shuffle':","if kind in ('shuffle','permdecay'):")
 if nam=='v33/epochs':src=src.replace('else 1]','else 3]').replace("design(z,a,kind,","design(z,a,'permdecay' if model=='PermDecay' else kind,").replace("design(z,i,kind,","design(z,i,'permdecay' if model=='PermDecay' else kind,")
 if nam=='v33/fold33':
  src=src.replace("  yield name,dev,test", """  yield name,dev,test
 allidx=np.arange(len(d))
 for rep in range(3):
  for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=7100+rep).split(allidx,y)):
   yield f'u{rep}f{f}',a,b""")
 p.write_text(src,'utf-8')
from base33 import *
import neural,trees,epochs,fold33
from mapping import *
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'workflow'))
import db_guard
c=db_guard.connect('SA_AKI_S9C_8640','MIMIC31',10*1024**3)
print(c.execute("select current_setting('temp_directory')").fetchone())
q=pd.read_parquet(r/'private/cohort_local.parquet').query('branch=="S9c" & step!="unknown"')
u=pd.read_parquet(r/'private/clinical.parquet')
d=q.merge(u.drop(columns=[k for k in q if k in u and k not in ['stay_id','subject_id','t','era','y','hadm_id']]),on=['stay_id','subject_id','t','era','y','hadm_id'],validate='1:1').sort_values(['subject_id','intime','stay_id']).reset_index(drop=True)
assert d.subject_id.is_unique and len(d)==8640 and d.y.sum()==609 and (d.ready<=d.t).all()
assert (d.dtime<=d.t).all() and (d.index_time<=d.t).all() and not (d.any_aki<d.index_time).any()
assert ((d.dtime-d.soi).dt.total_seconds()/3600).between(-48,24).all()
d['main']=d.step.eq('separated');d['use']=True;d['rid']=np.arange(1,len(d)+1);d['y']=d.y.astype(float)
print(d.groupby('era').y.agg(['size','sum']))
d.to_parquet(P/'cohort.parquet',index=False)
d[['rid','subject_id','stay_id','era','lo','hi','main','use','y']+trees.m.STATIC].to_csv(P/'features.csv',index=False)
for f in ['labs31','vitals','meds']:c.execute(f"create view {f} as select * from '{(w/'private'/f).as_posix()}.parquet'")
c.register('idx',d[['rid','stay_id','subject_id','hadm_id','intime','t']])
s=(w/'code/cohort.py').read_text(encoding='utf-8-sig')
chunk=s[s.index('names=list(VITAL)'):s.index('c.execute("copy meas')]
Path('measure9.py').write_text(chunk,'utf8')
exec(chunk)
audit=c.execute("select rid,max(avail) avail,min(dur) dur,count(*) n from meas where ok group by 1").df()
assert audit.avail.max()<=21600 and audit.dur.min()>=0
audit.to_csv(P/'audit.csv',index=False)
z=c.execute("""with x as (select rid,j,tm,min(avail) known,arg_min(val,avail order by val) val from meas where ok group by 1,2,3)
 select rid-1 i,j,greatest(0,ceil(known/3600)::int-1) b,count(*) n,first(val order by known,tm) f,last(val order by known,tm) v
 from x group by 1,2,3 order by 1,2,3""").df()
c.close()
x=np.full((len(d),6,len(names)),np.nan,'f');cnt=np.zeros_like(x,dtype='i')
ix=z.i,z.b,z.j;cnt[ix]=z.n;x[ix]=z.v;x[:,:,-len(MED):]=np.nan_to_num(x[:,:,-len(MED):])
first=np.full((len(d),len(names)),np.nan,'f');g=z.drop_duplicates(['i','j']);first[g.i,g.j]=g.f
first[:,-len(MED):]=x[:,:,-len(MED):].max(1)
np.savez_compressed(P/'seq.npz',rid=d.rid.to_numpy(),x=x,counts=cnt,first=first,names=np.array(names))
assert np.array_equal(d.groupby('era').size().loc[['dev','test']], [4922,3069])
assert d.loc[d.era=='test','y'].sum()==273 and d.loc[d.era=='dev','y'].sum()==293
print('extracted',x.shape,len(list(fold33.jobs(d))),len(audit),audit.n.sum())
# Local rebuild: source funnel for new report, without V3.3 overlap comparator.
import shutil
shutil.copyfile(r/'tables/funnel.csv',S/'funnel.csv')
