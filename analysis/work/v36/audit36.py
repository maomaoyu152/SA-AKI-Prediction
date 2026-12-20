"""Point-in-time reconstruction and alternative label challenge. S9c remains intact."""
from base36 import *
import mapping
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'workflow'))
import db_guard
w=Path(os.environ.get('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))/'private'
conn=db_guard.connect('SA_AKI_V36','MIMIC31',10*1024**3)
assert Path(conn.execute("select current_setting('temp_directory')").fetchone()[0]).resolve()==tmp.resolve()
conn.execute("set threads=3; set memory_limit='2100MB';set preserve_insertion_order=false")
for nm in ['labs31','vitals','proced','dx','adm','bmi0','hx']:
 conn.execute(f"create view {nm} as from '{(w/(nm+'.parquet')).as_posix()}'")
conn.register('panel',co[['rid','stay_id','hadm_id','subject_id','admittime','intime','t','e','deathtime','dischtime']])
op=conn.execute
clock=[]
def mark(name,n):clock.append(dict(test=name,count=int(n)))
# Independent replay of the 33 ICU columns. No death time used as an input.
rules=pd.DataFrame([(id,k,*mapping.LIMITS[k]) for k,ids in {**mapping.VITAL,**mapping.LAB}.items() for id in ids],columns=['itemid','field','lo','hi'])
conn.register('rules',rules)
op("""create temp table dyn as with z as (
 select rid,itemid,charttime tm,storetime st,intime,t,valuenum v from panel join labs31 using(stay_id,subject_id,hadm_id)
 union all select rid,itemid,charttime,storetime,intime,t,if(itemid=223761,(valuenum-32)*5/9,valuenum) from panel join vitals using(stay_id,subject_id,hadm_id))
 select rid,field,tm,st,t,epoch(greatest(tm,st)-intime) av,v
 from z join rules using(itemid) where tm>=intime and tm<=t and v between lo and hi""")
dd=op("""with vis as (
 select *,greatest(1,ceil(av/3600)) hr from dyn where st<=t
 qualify row_number() over(partition by rid,field,tm order by av,v)=1)
 select rid,field,arg_max(v,(av,tm)) lastval,arg_min(v,(av,tm)) firstval,count(distinct hr) nh,max(av) ma
 from vis group by rid,field""").df()
mark('T_sampled_held_back_rows',op('select count(*) from dyn where st>t or st is null').fetchone()[0])
mark('T_last_dynamic_after',sum(dd.ma>21600))
assert dd.ma.max()<=21600
q=build()['Direct'];results=[]
def verify(k,u,v,tol=1e-6):
 u=np.asarray(u,float);v=np.asarray(v,float)
 errors=(~np.isclose(u,v,atol=tol,rtol=1.e-6,equal_nan=True)).sum()
 results.append(dict(feature=k,rows=len(u),missing=int(np.isnan(u).sum()),mismatch=errors))
 if errors:print('review feature',k,errors)
for k in q.columns[8:41]:
 field=k.split('_',1)[1]
 ss=dd[dd.field==field].set_index('rid').reindex(co.rid)
 u=ss.lastval.astype('f') if k.startswith('Last') else (ss.lastval.astype('f')-ss.firstval.astype('f')).where(ss.nh>1)
 verify(k,u,q[k])
# Point-in-time renal labs, also feed the sampling-time-only outcome challenge.
op("""create temp table raw as select p.rid,p.stay_id,p.t,p.intime,p.admittime,p.subject_id,
 a.hadm_id=p.hadm_id and a.charttime>=p.admittime sameadm,a.hadm_id is null outside,
 a.charttime tm,a.storetime st,a.valuenum cr,a.specimen_id
 from panel p join labs31 a using(stay_id,subject_id)
 where a.itemid in (50912,52546) and a.valuenum between .1 and 40 and a.valueuom='mg/dL'
 and a.charttime>=p.intime-interval 365 day and a.charttime<=least(p.e,p.dischtime,p.deathtime)
 and (a.charttime<p.intime or a.hadm_id=p.hadm_id)""")
mark('postT_sample_stored_by_T',op("select count(*) from raw where tm>t and st<=t").fetchone()[0])
mark('crossing_specimens',op('select count(*) from (select rid,specimen_id from raw where specimen_id is not null group by all having bool_or(tm<=t) and bool_or(tm>t))').fetchone()[0])
op("""create temp table visible as select rid,stay_id,tm,avg(cr) cr,bool_and(outside) outpatient,
 bool_or(sameadm) sameadm from raw where tm<=t and st<=t group by rid,stay_id,tm""")
rh=op("""with daily as (select v.rid,v.tm::date,median(cr) val from visible v join panel p using(rid) where outpatient
 and tm<=intime-interval 8 day and not exists(select * from adm a where p.subject_id=a.subject_id and tm between a.admittime and a.dischtime) group by 1,2),
 hist as (select rid,median(val) h from daily group by rid having count(*)>=2),
 recent as (select rid,min(cr) filter(where tm>=intime-interval 7 day and tm<intime) wk,
 arg_min(cr,tm) filter(where tm>=intime) fst from visible join panel using(rid) group by 1)
 select rid,h,wk,fst,coalesce(h,wk,fst) refcr from panel left join hist using(rid) left join recent using(rid) order by rid""").df()
assert np.array_equal(rh.rid,co.rid)
conn.register('rh',rh)
rv=op("""with measured as (select rid,tm,cr,t,intime,h,wk,fst,
 min(cr) over(partition by rid order by tm range between interval 48 hour preceding and interval 1 microsecond preceding) low2,
 min(cr) over(partition by rid order by tm range between interval 7 day preceding and interval 1 microsecond preceding) low7
 from visible join panel using(rid) join rh using(rid) where sameadm),
 calc as (select *,coalesce(cr+1e-8>=low2+.3 or cr+1e-8>=1.5*low7,false) inc,
 coalesce(h,if(tm<intime,low7,wk),if(tm>=intime,fst,null),low7) refval from measured),
 roll as (select *,bool_or(inc) over(partition by rid order by tm range between interval 7 day preceding and current row) ac from calc)
 select rid,max(case when ac and (cr+1e-8>=3*refval or cr>=4) then 3 when ac and cr+1e-8>=2*refval then 2
 when inc or ac and cr+1e-8>=1.5*refval then 1 else 0 end) stg,arg_max(cr,tm) latest,
 first(cr-low2 order by tm desc) delta,epoch(max(t)-max(tm))/3600 lag_hr,countif(tm>=t-interval 48 hour) n48 from roll group by rid""").df().set_index('rid').reindex(co.rid).reset_index()
z=dict(stage=rv.stg.eq(1),unseen=rv.latest.isna(),logbase=np.log(rh.refcr.clip(.2,15)),logratio=np.log((rv.latest/rh.refcr).clip(.25,5)),
 delta=rv.delta.clip(-2,3),delta_missing=rv.delta.isna(),delay=np.log1p(rv.lag_hr.clip(0,72)),freq=np.log1p(rv.n48.fillna(0)),hist=rh.h.notna(),first=rh.h.isna()&rh.wk.isna())
for k,v in z.items():verify(k,v,q[k])
mark('visible_stage2_or_above',rv.stg.ge(2).sum())
static=op("""select rid,coalesce(dm,0) dm,coalesce(ht,0) ht,coalesce(ckd,0) ckd,coalesce(hf,0) hf,coalesce(cirrhosis,0) cirrhosis,
 bmi,bmi_date<admittime::date ok from panel left join hx using(stay_id) left join bmi0 using(stay_id) order by rid""").df()
assert static.ok.fillna(True).all()
for k in q.columns[:8]:verify(k,static[k] if k in static else co[k],q[k])
# Alternative stage checks only. First apply historical minimum, then apply temporal filters.
op("""create temp table allcr as select rid,tm,max(t) t,bool_or(sameadm) sameadm,avg(cr) cr,
 avg(cr) filter(where st<=t and tm<=t) vis,min(st) reported
 from raw group by rid,tm""")
def alternative(include_history):
 flt='' if include_history else 'where sameadm'
 return op(f"""with nums as (select *, min(cr) over w7 m7,min(vis) over w7 v7,min(cr) over w2 m2,min(vis) over w2 v2
 from allcr {flt} window w7 as (partition by rid order by tm range between interval 7 day preceding and interval 1 microsecond preceding),
 w2 as (partition by rid order by tm range between interval 48 hour preceding and interval 1 microsecond preceding)),
 staged as (select *,coalesce(cr+1e-8>=2*m7 or (cr>=4 and (cr+1e-8>=1.5*m7 or cr+1e-8>=m2+.3)),false) severe,
 coalesce(vis+1e-8>=2*v7 or (vis>=4 and (vis+1e-8>=1.5*v7 or vis+1e-8>=v2+.3)),false) known from nums where sameadm)
 select rid,bool_or(tm<=t and severe) early,bool_or(tm<=t and known) known,bool_or(tm>t and severe) outcome from staged group by rid""").df().set_index('rid').reindex(co.rid,fill_value=False)
sets={};counts=[]
for typ,hist in [('admission',False),('wider',True)]:
 alt=alternative(hist)
 a=alt.early.values;b=alt.known.values;new=alt.outcome.values|co.kt.notna().values
 sets.update({typ+'_early':a,typ+'_seen':b,typ+'_event':new})
 for part,ix in [('all',allidx),('dev',tr),('late',te)]:
  keep=ix[~a[ix]]
  counts.append(dict(rule=typ,panel=part,pre_sample=int(a[ix].sum()),pre_known=int(b[ix].sum()),n=len(keep),original=int(y[keep].sum()),new=int(new[keep].sum()),
    added=int(((y[keep]==0)&new[keep]).sum()),lost=int(((y[keep]==1)&~new[keep]).sum())))
cp=save(counts,'relabel36');print(cp.to_string(index=False))
assert (cp.original+cp.added-cp.lost==cp.new).all()
v=op(f"""select distinct rid from panel join proced using(subject_id,hadm_id) where itemid in {mapping.KRT}
 and statusdescription in ('FinishedRunning','Stopped','Paused') and starttime>t and starttime<=least(e,deathtime,dischtime)""").df()
sets['run_only']=(co.kt.notna()&~co.rid.isin(v.rid)).values
sets['run_alone']=sets['run_only']&co.crtime.isna().values
es=op("""select distinct rid from dx join panel using(hadm_id,subject_id) where regexp_matches(icd_code,'^(N186|5856|Z992|V451|V56)')""").df()
sets['esrd_late_code']=co.rid.isin(es.rid).values
conn.register('time_cr',co[['rid','crtime']])
late=op('select rid from allcr join panel using(rid) join time_cr using(rid) where tm=crtime and reported>e').df()
sets['late_report']=co.rid.isin(late.rid).values
s=R.parent/'v331/private'
el=op(f"""select code,count(*) n,countif(case when code=5 then coalesce(knownstage,0)<2 when code=2 then visible_kt is null
 when code=4 then coalesce(knownstage,0)=0 else false end) discordant from '{s.as_posix()}/steps_local.parquet' v
 join '{s.as_posix()}/clinical.parquet' b using(stay_id) where branch='S9c' group by code order by code""").df()
print(el.to_string(index=False));save(el,'eligibility36')
conn.close()
sets['high_now']=((rv.latest>=4)|(rv.latest+1e-8>=2*rh.refcr)).values
sets['unknown']=rv.latest.isna().values
for k,v in sets.items():mark(k,v.sum())
print(save(clock,'clocks36').to_string(index=False))
tab=save(results,'features36')
assert len(tab)==51 and tab.mismatch.sum()==0
np.savez(V/'flags.npz',**sets)
