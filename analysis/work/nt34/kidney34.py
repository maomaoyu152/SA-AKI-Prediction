"""Landmark-only renal signal, S9c. Run python -X utf8 -B kidney34.py under the authorized project.
No label or post-landmark sample is used in features. Historical baseline follows the existing hierarchy.
"""
from pathlib import Path
import os,sys,json,subprocess
D=Path(__file__).resolve().parent
Q=D/'renalqc';P=D/'private';R=D/'tables'
for dr in [Q,P,R]:dr.mkdir(exist_ok=True,parents=True)
W=Path(os.environ.get('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
C=Path(os.environ.get('S9C_ROOT',D.parent/'s9c'))/'v33/private/cohort.parquet'
guard=Path(__file__).resolve().parents[2]/'workflow'
sys.path.insert(0,str(guard))
import db_guard
import pandas as pd,numpy as np
conn=db_guard.connect('SA_AKI_NT34_renal','MIMIC31',5*1024**3)
tmp=conn.execute("select current_setting('temp_directory')").fetchone()[0]
assert Path(tmp).resolve()==(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_NT34_renal/MIMIC31').resolve()
conn.execute("set threads=2;set memory_limit='850MB';set preserve_insertion_order=false")
print('guard',tmp,flush=True)
conn.execute(f"""create temp view panel as
select rid,subject_id,stay_id,hadm_id,admittime,intime,t from '{C.as_posix()}';
create temp view raw as select * from '{(W/'private/labs31.parquet').as_posix()}';
create temp view admissions as select * from '{(W/'private/adm.parquet').as_posix()}';
create temp table vis as
select a.stay_id,a.hadm_id=p.hadm_id and charttime>=p.admittime sameadm,a.hadm_id is null noadm,charttime tm,a.storetime st,valuenum cr
from raw a join panel p using(stay_id,subject_id)
where a.itemid in (50912,52546) and valuenum between .1 and 40 and valueuom='mg/dL'
and charttime between p.intime-interval 365 day and p.t and storetime<=p.t
and (charttime<p.intime or a.hadm_id=p.hadm_id);
create temp table times as
select stay_id,tm,avg(cr) scr,bool_and(noadm) noadm from vis group by 1,2;
create temp table pref as
with dated as (
select x.stay_id,x.tm::date dy,median(x.scr) md
from times x join panel p using(stay_id) where noadm and tm<=p.intime-interval 8 day
and not exists (select 1 from admissions a where p.subject_id=a.subject_id and x.tm between a.admittime and a.dischtime)
group by 1,2),
h as (select stay_id,median(md) hist from dated group by 1 having count(*)>=2),
recent as (select p.stay_id,min(x.scr) filter (tm<intime) wk,
arg_min(x.scr,x.tm) filter (tm>=intime) fst,min(tm) filter (tm>=intime) fsttm
from times x join panel p using(stay_id) where tm>=p.intime-interval 7 day group by 1)
select p.stay_id,h.hist,r.wk,r.fst,r.fsttm,coalesce(h.hist,r.wk,r.fst) as refval,
case when h.hist is not null then 'hist' when r.wk is not null then 'week' when r.fst is not null then 'first' else 'none' end src
from panel p left join h using(stay_id) left join recent r using(stay_id);
create temp table nowlab as
select stay_id,tm,avg(cr) scr from vis where sameadm group by 1,2;
create temp table nowclock as
with lagged as (
select a.*, p.t,p.intime,min(scr) over w7 m7,min(scr) over w2 m2 from nowlab a join panel p using(stay_id)
window w7 as (partition by stay_id order by tm range between interval 7 day preceding and interval 1 microsecond preceding),
w2 as (partition by stay_id order by tm range between interval 48 hour preceding and interval 1 microsecond preceding)),
signals as (select *,coalesce(scr+1e-8>=1.5*m7 or scr+1e-8>=m2+.3,false) inc,
coalesce(hist,case when tm<intime then m7 else wk end,case when tm>=fsttm then fst end,m7) rv
from lagged join pref using(stay_id)),
z as (select *,bool_or(inc) over (partition by stay_id order by tm range between interval 7 day preceding and current row) acute from signals)
select *,case when acute and (scr+1e-8>=3*rv or scr>=4) then 3 when acute and scr+1e-8>=2*rv then 2 when inc or (acute and scr>=1.5*rv) then 1 else 0 end stage from z;
""")
d=conn.execute("""with agg as (select stay_id,max(stage) as highest,max(tm) recent_tm,arg_max(scr,tm) recent_scr,
first(scr-m2 order by tm desc) delta48,count(*) filter (tm>=t-interval 48 hour) n48 from nowclock group by 1),
clocks as (select stay_id,max(greatest(tm,st)) clk,count(*) nsrc from vis group by 1)
select p.rid,p.stay_id,coalesce(highest=1,false)::int visible1,(recent_tm is null)::int no_pre,
b.refval as base,a.recent_scr as "last",a.recent_scr/b.refval as ratio,a.delta48 as "change",
epoch(t-recent_tm)/3600 as "lag",coalesce(a.n48,0)::int n48,(src='first')::int first_source,(src='hist')::int hist_source,
highest as "high",src,epoch(c.clk-p.t) avail,c.nsrc
from panel p join pref b using(stay_id) left join agg a using(stay_id) left join clocks c using(stay_id) order by rid""").df()
labs=conn.execute("select rid,tm,t,scr from nowlab join panel using(stay_id) order by rid,tm").df()
conn.close()
old=pd.read_parquet(C,columns=['rid','stay_id','base','knownstage','source','era']).sort_values('rid').reset_index(drop=True)
assert len(d)==8640 and d.stay_id.is_unique and np.array_equal(old.stay_id,d.stay_id) and np.array_equal(d.rid,np.arange(1,8641))
assert d.base.notna().all() and d.avail.max()<=0 and (labs.tm<=labs.t).all()
nmis=int((~np.isclose(d.base,old.base)).sum())
smis=int((d.src!=old.source).sum())
vmis=int((d.visible1!=old.knownstage.eq(1).fillna(False).astype(int)).sum())
print('n,miss,nvis,base mismatch,source mismatch,stage1 mismatch',len(d),d.no_pre.sum(),d.visible1.sum(),nmis,smis,vmis,flush=True)
assert nmis==smis==vmis==0
# Independent derivation of all current measurements after time and admission filtering.
keep=labs.drop_duplicates('rid',keep='last').set_index('rid')
lag=(keep.t-keep.tm).dt.total_seconds()/3600
mins=labs.join(keep.tm.rename('latest'),on='rid')
mins=mins[(mins.latest>mins.tm)&(mins.latest-mins.tm<=pd.Timedelta(hours=48))].groupby('rid').scr.min()
cnt=labs[labs.t-labs.tm<=pd.Timedelta(hours=48)].groupby('rid').size()
last=d.rid.map(keep.scr)
assert np.allclose(d['last'],last,equal_nan=True) and np.array_equal(d.no_pre,last.isna().astype(int))
assert np.allclose(d.lag,d.rid.map(lag),equal_nan=True) and np.allclose(d.change,last-d.rid.map(mins),equal_nan=True)
assert np.array_equal(d.n48,d.rid.map(cnt).fillna(0)) and np.allclose(d.ratio,last/old.base,equal_nan=True)
assert np.array_equal(d.first_source,old.source.eq('first').astype(int)) and np.array_equal(d.hist_source,old.source.eq('hist').astype(int))
audit=[];checks=[]
for tag,m in [('all',d.rid>0),('dev',old.era.eq('dev')),('test',old.era.eq('test')),('uncertain',~old.era.isin(['dev','test']))]:
 a=d[m]
 audit.append(dict(panel=tag,n=len(a),visible1=int(a.visible1.sum()),no_pre=int(a.no_pre.sum()),n48_zero=int(a.n48.eq(0).sum()),change_missing=int(a.change.isna().sum()),first_source=int(a.first_source.sum()),hist_source=int(a.hist_source.sum()),sources=int(a.nsrc.sum()),avail_max_seconds=float(a.avail.max()),late_inputs=int(a.avail.gt(0).sum()),visible_stage2_or_more=int(a.high.ge(2).sum())))
 for k,s in [('n',len(old[m])),('visible1',old.knownstage[m].eq(1).sum()),('no_pre',last[m].isna().sum()),('n48_zero',d.rid[m].map(cnt).isna().sum()),('change_missing',d.rid[m].map(mins).isna().sum()),('first_source',old.source[m].eq('first').sum()),('hist_source',old.source[m].eq('hist').sum())]:
  checks.append((tag+'_'+k,int(s),audit[-1][k],0,1))
output=d.drop(columns=['high','src','avail','nsrc'])
assert output.select_dtypes('number').shape[1]==12
pd.DataFrame(audit).to_csv(R/'renal_audit.csv',index=False)
pd.DataFrame(checks,columns='ref raw shown places scale'.split()).to_csv(Q/'numbers.csv',index=False)
pd.DataFrame(dict(available_end=np.ceil(d.avail).astype(int),event='NONE')).to_csv(Q/'clocks.csv',index=False)
output.to_parquet(P/'renal.parquet',index=False)
spec=dict(run='S9c-renal34',checks=[dict(profile='numbers',csv='renalqc/numbers.csv',expected=28),dict(profile='prediction',csv='renalqc/clocks.csv',expected=8640)],evidence=['kidney34.py','tables/renal_audit.csv'])
# qc.py is restricted to local evidence below the validation JSON directory.
import shutil
for p in [Path(__file__).resolve(),R/'renal_audit.csv']:shutil.copyfile(p,Q/p.name)
spec['checks'][0]['csv']='numbers.csv';spec['checks'][1]['csv']='clocks.csv'
spec['evidence']=['kidney34.py','renal_audit.csv']
(Q/'checks.json').write_text(json.dumps(spec),encoding='utf8')
print(pd.DataFrame(audit).to_string(index=False),flush=True)
subprocess.run([sys.executable,'-I',str(guard/'qc.py'),'check',str(Q/'checks.json')],check=True)
