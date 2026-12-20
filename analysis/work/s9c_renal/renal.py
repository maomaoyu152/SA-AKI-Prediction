"""S9c kidney sensitivity using S9c extracts and targeted original output. No change to eligibility or model labels."""
from pathlib import Path
import os,sys,json,subprocess
D=Path(__file__).resolve().parent
P=D/'private';P.mkdir(parents=True,exist_ok=True)
W=Path(os.getenv('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
U=Path(os.getenv('V331_WORK',D.parent/'v331'))
guard=Path(__file__).resolve().parents[2]/'workflow'
sys.path.insert(0,str(guard))
import db_guard
import numpy as np,pandas as pd
c=db_guard.connect('SAAKI_S9c_Renal','MIMIC31',10*1024**3)
tmp=c.execute("select current_setting('temp_directory')").fetchone()[0]
assert Path(tmp).resolve()==(Path(os.environ['SA_AKI_SPILL'])/'SAAKI_S9c_Renal/MIMIC31').resolve()
print('DuckDB',tmp,flush=True)
c.execute("set threads=2;set memory_limit='950MB'")
for name,root in [('clinical',U),('cohort_local',U),('vitals',W),('uvol31',W)]:
 c.execute(f"create view {name} as select * from '{(root/'private'/name).as_posix()}.parquet'")
c.execute("""create temp table panel as
 select u.branch,u.step,u.index_time,m.* from cohort_local u join clinical m using(subject_id,stay_id,hadm_id)
 where u.branch in ('S9c') and u.y is not distinct from m.y and u.t=m.t and u.era=m.era;
 create temp table firsts as select distinct stay_id,hadm_id,subject_id,intime,t,e,dischtime,deathtime,outtime,kt from panel;
""")
assert c.execute('select count(*)=count(distinct stay_id) from firsts').fetchone()[0]
assert not c.execute("select count(*) from panel where any_severe<=t or kt<=t or any_aki<index_time or base is null or index_time>t").fetchone()[0]
import csv,gzip
raw=Path(os.environ['MIMIC_ROOT'])/'icu/outputevents.csv.gz'
cache=(P/'outputs_S9c.parquet').as_posix()
if not Path(cache).is_file():
 with gzip.open(raw,'rt',encoding='utf8') as z:cols=next(csv.reader(z))
 assert {'stay_id','hadm_id','subject_id','charttime','itemid','value','valueuom'}.issubset(cols)
 types={i:('INTEGER' if i in ('subject_id','hadm_id','stay_id','itemid') else 'TIMESTAMP' if i in ('charttime','storetime') else 'VARCHAR') for i in cols}
 c.execute(f"""copy (select stay_id,itemid,charttime tm,try_cast(value as double) ml,valueuom,
 charttime>t after_t,kt is null or charttime<kt before_kt
 from read_csv('{raw.as_posix()}',header=true,columns={types},auto_detect=false,delim=',',quote='"',escape='"',parallel=false,max_line_size=2097152)
 join firsts using(subject_id,hadm_id,stay_id)
 where charttime between intime and least(e,deathtime,dischtime,outtime)
 and itemid in (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489,226566)) to '{cache}' (format parquet)""")
c.execute(f"create temp table outputraw as from '{cache}'")
assert not c.execute("""select count(*) from (select stay_id,itemid,tm,ml from outputraw where itemid<>226566
 except all select stay_id,itemid,charttime,vol from uvol31)""").fetchone()[0]
link=c.execute("""select count(*) rows_total,countif(itemid=226566) item226566,countif(itemid=226559) foley_n,countif(coalesce(lower(valueuom),'NA')!='ml') missing_or_non_ml,countif(itemid=226559 and coalesce(lower(valueuom),'NA')!='ml') foley_missing_or_non_ml from outputraw""").df()
link.to_csv(D/'renal_link.csv',index=False)
print(link.T)
# END_INPUT
c.execute("""create temp table mass as
 select stay_id,median(valuenum) kg,max(valuenum)/min(valuenum)<=1.10 agreed from vitals
 join firsts using(stay_id,subject_id,hadm_id)
 where itemid in(226512,224639) and valueuom='kg' and valuenum between 25 and 300
 and charttime between intime and t and storetime<=t group by 1;
 create temp table records as
 select stay_id,count(distinct tm) filter(where itemid not in(226566,227488,227489) and ml>=0 and lower(valueuom)='ml') n_tm,
 bool_or(itemid in(226566,227488,227489)) irrigation,
 bool_and(itemid=226559) only_foley from outputraw group by 1;
 create temp table windows as
 with x as (select stay_id,tm,
 if(count(*)=1 and bool_and(coalesce(lower(valueuom)='ml' and ml between 0 and 2000,false)),max(ml),null) vol
 from outputraw join records using(stay_id) where only_foley and before_kt group by 1,2),
 a as (select *,lag(tm) over(partition by stay_id order by tm) prevtm from x),
 b as (select *,sum(vol) over w v12,max(vol) over w vmax,bool_and(prevtm>=t) over w post12,
 count(vol) over w n12,countif(tm-prevtm=interval 1 hour) over w exact12,kg,t
 from a join mass using(stay_id) join firsts using(stay_id) where agreed and tm>=intime window w as (partition by stay_id order by tm rows between 11 preceding and current row))
 select stay_id,tm,post12,v12<6*kg low12,vmax<0.5*kg every_low,v12=0 anuric from b
 where tm>t and n12=12 and exact12=12;
 create temp table uo as
 select stay_id,count(*) n_windows,bool_or(low12) low12,bool_or(every_low) every_low,bool_or(anuric) anuric,
 bool_or(post12) post12,bool_or(post12 and low12) lowpost from windows group by 1;
 create temp table fullset as select q.*,m.kg,m.agreed,r.n_tm,r.only_foley,r.irrigation,u.* exclude(stay_id)
 from panel q left join mass m using(stay_id) left join records r using(stay_id) left join uo u using(stay_id);""")
# Independent construction, elapsed-hour self join. Require 13 consecutive timestamps with no extra entries.
alt=c.execute("""with g as (select stay_id,tm,
 if(count(*)=1 and min(ml)>=0 and max(ml)<=2000 and min(lower(valueuom))='ml',max(ml),null) v from outputraw
 where before_kt group by 1,2),
 w as (select x.stay_id,x.tm,count(*) nh,sum(y.v) filter(where y.tm>x.tm-interval 12 hour) total,
 count(y.v) filter(where y.tm>x.tm-interval 12 hour) nvalid,countif(epoch(x.tm-y.tm)%3600=0) nhh
 from g x join g y using(stay_id)
 where y.tm between x.tm-interval 12 hour and x.tm group by 1,2)
 select stay_id,tm,total/(12*kg)<.5 low12,tm>=t+interval 12 hour post12 from w join records using(stay_id)
 join mass using(stay_id) join firsts using(stay_id)
 where nh=13 and nhh=13 and nvalid=12 and agreed and only_foley order by 1,2""").df()
assert alt.equals(c.execute('select stay_id,tm,low12,post12 from windows order by 1,2').df())
rules={'full':'observed','separated':"step='separated'",'dev':"era='dev' and observed",'test':"era='test' and observed",'uncertain':"step='uncertain'",'unknown':"step='unknown'"}
rows=[]
for key,condition in rules.items():
 branch='S9c'
 rows.append(c.execute(f"""select '{key}' pop,count(*) n,count(y) observed,countif(y=1) events,
 countif(n_tm>=1) any_urine,count(kg) weight,countif(agreed) weight_consistent,
 countif(irrigation) irrigation,countif(only_foley) foley_only,countif(n_tm>=12 and kg is not null) twelve_records_weight,
 count(n_windows) assessable,countif(low12) low12,countif(anuric) anuric,countif(every_low) every_hour_low,
 countif(y=1 and n_windows>0) assessable_legacy,countif(low12 and y=1) both_pos,countif(low12 and y=0) uo_only,
 countif(every_low and y=0) uo_only_every_hour,countif(low12 and y is null) uo_unknown,countif(n_windows>0 and (low12 or y=1)) union_pos,
 countif(post12) post6_assessable,countif(lowpost) post6_low,countif(lowpost and y=0) post6_only
 from fullset where branch='{branch}' and ({condition})""").df())
uo=pd.concat(rows).set_index('pop').fillna(0).astype('int64')
uo.to_csv(D/'renal_urine.csv')
print(uo.T)
c.execute("""create temp table base_check as
 select *,case when fst is not null and observed then (krt or coalesce(old_proxy,false))::int end proxy_min
 from fullset where branch='S9c' and observed""")
baseline=[]
for key,condition in list(rules.items())[:5]:
 baseline.append(c.execute(f"""select '{key}' pop,count(*) n,countif(y=1) events,
 countif(earlystage is null) no_stage_before_t,countif(earlystage=1) early1,countif(y=1 and earlystage=1) early1_events,
 countif(knownstage=1) known1,countif(y=1 and knownstage=1) known1_events,
 countif(any_aki=index_time) tied_index,countif(y=1 and any_aki=index_time) tied_index_events,
 countif(any_aki<index_time) prior_aki,countif(any_severe<=t or kt<=t) prior_severe,
 countif(stage=2) stage2,countif(stage=3) stage3,countif(krt) krt,countif(krt and crtime is null) krt_only,countif(krt and crtime is not null) both_pos,
 countif(not krt and crtime is not null) cr_only,
 countif(source='hist') hist,countif(source='week') as wk_count,countif(source='first') as fst_count,
 countif(source='hist' and y=1) hist_events,countif(source='week' and y=1) week_events,countif(source='first' and y=1) first_events,
 count(y_first) comparable,countif(y_first is not null and y=1) primary_same,
 countif(y_first=1) first_acute,countif(y=1 and y_first=0) lost_first,countif(y=0 and y_first=1) added_first,
 countif(y_min=1) min_acute,countif(y=1 and y_min=0) lost_min,countif(y=0 and y_min=1) added_min,
 countif(proxy_min=1) min_no_acute,countif(y=1 and proxy_min=0) lost_proxy,countif(y=0 and proxy_min=1) added_proxy
 from base_check where ({condition})""").df())
base=pd.concat(baseline).set_index('pop').fillna(0).astype('int64')
base.to_csv(D/'renal_baseline.csv')
print(base.T)
d=c.execute("""select stay_id,y,step,era,kt,crtime,stage,fst,nad,y1,y2,old_proxy,any_aki,index_time,t,earlystage,source,observed from fullset where branch='S9c'""").df()
assert d.stay_id.is_unique and len(d)==9756
c.close()
# Aggregate-level checks with independent computations and stored funnel counts.
shown_u=pd.read_csv(D/'renal_urine.csv').set_index('pop')
shown_b=pd.read_csv(D/'renal_baseline.csv').set_index('pop')
funnel=pd.read_csv(U/'tables/funnel.csv').query("branch=='S9c'").iloc[0]
numbers=[];flows=[]
def check_number(k,a,b):
 assert a==b,(k,a,b)
 numbers.append((k,int(a),int(b),0,1))
for g,a in [('full',d.observed),('separated',d.step.eq('separated')),('dev',d.observed & d.era.eq('dev')),('test',d.observed & d.era.eq('test')),('uncertain',d.step.eq('uncertain')),('unknown',~d.observed)]:
 p=d[a];e=shown_u.loc[g];v=alt[alt.stay_id.isin(p.stay_id)]
 q=p[p.y.eq(0)]
 for k,z in dict(n=len(p),events=p.stage.gt(1).sum(),assessable=v.stay_id.nunique(),low12=v[v.low12].stay_id.nunique(),uo_only=q.stay_id.isin(v.loc[v.low12,'stay_id']).sum(),post6_assessable=v[v.post12].stay_id.nunique(),post6_only=q.stay_id.isin(v.loc[v.low12&v.post12,'stay_id']).sum()).items():
  check_number(g+k,z,e[k])
 if g=='unknown':continue
 j=shown_b.loc[g]
 assert p.fst.isna().eq(p.nad.isna()).all()
 h=p[p.fst.notna()];kt=h.kt.gt(h.t)
 for k,z in dict(events=(p.crtime.notna()|p.kt.gt(p.t)).sum(),stage3=p.stage.eq(3).sum(),krt_only=(p.kt.gt(p.t)&p.crtime.isna()).sum(),comparable=len(h),primary_same=h.stage.gt(1).sum(),first_acute=(kt|h.y1.fillna(False)).sum(),min_acute=(kt|h.y2.fillna(False)).sum(),min_no_acute=(kt|h.old_proxy.fillna(False)).sum(),prior_aki=p.any_aki.lt(p.index_time).sum(),tied_index=p.any_aki.eq(p.index_time).sum()).items():
  check_number(g+'_baseline_'+k,z,j[k])
 for k,nm in [('first','first_acute'),('min','min_acute'),('proxy','min_no_acute')]:
  check_number(g+'_delta_'+k,j.primary_same-j['lost_'+k]+j['added_'+k],j[nm])
for key,column in [('full','known'),('separated','n'),('unknown','unknown_n'),('dev','dev'),('test','late'),('uncertain','uncertain')]:
 check_number(key+'_funnel',funnel[column],shown_u.at[key,'n'])
for g in ['full','separated']:
 j=shown_b.loc[g]
 flows.extend([(g+'_stage',j.events,j.stage3,j.stage2),(g+'_source',j.n,j.wk_count+j['hist'],j.fst_count),(g+'_both',j.events,j.krt_only+j.cr_only,j.both_pos)])
pd.DataFrame(numbers,columns='ref raw shown places scale'.split()).to_csv(P/'checks.csv',index=False)
pd.DataFrame(flows,columns='ref incoming excluded remaining'.split()).to_csv(P/'flow.csv',index=False)
spec=dict(run='S9c-renal-assessment',checks=[dict(profile='numbers',csv='private/checks.csv',expected=113),dict(profile='flow',csv='private/flow.csv',expected=6)],evidence=['renal.py','renal_baseline.csv','renal_urine.csv','renal_link.csv'])
(D/'checks.json').write_text(json.dumps(spec),encoding='utf8')
subprocess.run([sys.executable,'-I',str(guard/'qc.py'),'check',str(D/'checks.json')],check=True)
