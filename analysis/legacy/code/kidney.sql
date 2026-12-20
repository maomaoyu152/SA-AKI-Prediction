-- Reference estimates & acute signals. All times represent clinical timestamps unless labelled known.
create temp table crt as
select a.stay_id,charttime tm,avg(valuenum) cr,
 avg(valuenum) filter(where a.storetime<=s.t) vis,
 bool_or(a.hadm_id=s.hadm_id) same_adm,
 bool_and(a.hadm_id is null) outside
from labs31 a join seps s using(stay_id,subject_id)
where itemid in(50912,52546) and valuenum between .1 and 40 and valueuom='mg/dL'
and charttime between intime-interval 365 day and least(s.dischtime,s.e,s.deathtime)
and (charttime<intime or a.hadm_id=s.hadm_id) group by 1,2;
create temp table base0 as
with dd as (select c.stay_id,tm::date dy,median(vis) md
from crt c join seps s using(stay_id)
where c.outside and tm<=intime-interval 8 day and vis is not null and not exists
(select 1 from adm a where a.subject_id=s.subject_id and c.tm between a.admittime and a.dischtime)
group by 1,2),
hist as (select stay_id,median(md) h from dd group by 1 having count(*)>=2),
rec as (select stay_id,min(vis) filter(where tm<intime) wk,
arg_min(vis,tm) filter(where tm>=intime) fst,min(vis) filter(where tm>=intime) nad,
min(tm) filter(where vis is not null and tm>=intime) fsttm
from crt join seps using(stay_id) where tm between intime-interval 7 day and t group by 1)
select s.stay_id,h,wk,fst,nad,fsttm,coalesce(h,wk,fst) as base,
case when h is not null then 'hist' when wk is not null then 'week' when fst is not null then 'first' else 'absent' end as source
from seps s left join hist using(stay_id) left join rec using(stay_id);
create temp table ktime as
with v as (select subject_id,hadm_id,starttime kt,storetime st,'procedure' typ from proced where itemid in $KRT
and statusdescription in ('FinishedRunning','Stopped','Paused')
union all select subject_id,hadm_id,charttime,storetime,'running' from vitals where (itemid in(224154,226457,226499) and valuenum>0) or itemid=227290)
select s.stay_id,min(kt) kt,arg_min(typ,kt order by typ) ktype,min(kt) filter(where st<=t) visible_kt
from seps s join v using(subject_id,hadm_id) where kt between admittime and least(s.dischtime,s.e,s.deathtime) group by 1;
create temp table stage_log as
with f as (select c.*,s.t,s.intime,s.sepsis_at,s.e,b.* exclude(stay_id),
min(cr) over w7 m7,min(cr) over w2 m2,min(vis) over w7 v7,min(vis) over w2 v2
from crt c join seps s using(stay_id) join base0 b using(stay_id)
where same_adm and tm>=admittime
window w7 as(partition by stay_id order by tm range between interval 7 day preceding and interval 1 microsecond preceding),
w2 as(partition by stay_id order by tm range between interval 48 hour preceding and interval 1 microsecond preceding)),
g as (select *,coalesce(h,case when tm<intime then m7 else wk end,case when tm>=fsttm then fst end,m7) r0,
coalesce(h,case when tm<intime then v7 else wk end,case when tm>=fsttm then fst end,v7) rv,
coalesce(cr+1e-8>=1.5*m7 or cr+1e-8>=m2+.3,false) inc,
coalesce(vis+1e-8>=1.5*v7 or vis+1e-8>=v2+.3,false) incv
from f),
a as (select *,bool_or(inc) over ww acute,bool_or(incv) over ww av from g
window ww as (partition by stay_id order by tm range between interval 7 day preceding and current row))
select *,case when acute and (cr+1e-8>=3*r0 or cr>=4) then 3 when acute and cr+1e-8>=2*r0 then 2 when inc or (acute and cr>=1.5*r0) then 1 else 0 end stg,
case when av and (vis+1e-8>=3*rv or vis>=4) then 3 when av and vis+1e-8>=2*rv then 2 when incv or (av and vis>=1.5*rv) then 1 else 0 end vstg
from a;
create temp table kidney as
with a as (
select stay_id,min(tm) filter(where stg>=1) any_aki,
min(tm) filter(where stg>=2) any_severe,
max(stg) filter(where tm<=t) earlystage,max(vstg) filter(where tm<=t) knownstage,
count(*) filter(where tm<=t) pre_n,count(*) filter(where tm>t) follow_n,
min(tm) filter(where tm>t and stg>=2) crtime,max(stg) filter(where tm>t) worst,
bool_or(acute and (cr+1e-8>=2*fst or cr>=4)) filter(where tm>t) y1,
bool_or(acute and (cr+1e-8>=2*nad or cr>=4)) filter(where tm>t) y2,
bool_or(cr+1e-8>=2*nad or cr>=4) filter(where tm>t) old_proxy,
max(tm) filter(where tm>t) lastfollow
from stage_log group by stay_id),
b as (select s.*,b.* exclude(stay_id),a.* exclude(stay_id),k.* exclude(stay_id),
coalesce(esrd,0) esrd,coalesce(hx.dm,0) dm,coalesce(hx.hf,0) hf,coalesce(hx.ht,0) ht,coalesce(hx.ckd,0) ckd,coalesce(hx.cirrhosis,0) cirrhosis,bmi,
coalesce(kt>t,false) as krt,coalesce(deathtime<=e,false) death24,
least(crtime,case when kt>t then kt end) evtime,
coalesce(a.follow_n,0)>0 or death24 or krt observed
from seps s join base0 b using(stay_id) left join a using(stay_id) left join ktime k using(stay_id)
left join hx using(stay_id) left join bmi0 using(stay_id))
select *,case when observed then (evtime is not null)::int end y,
case when observed and fst is not null then (krt or coalesce(y1,false))::int end y_first,
case when observed and nad is not null then (krt or coalesce(y2,false))::int end y_min,
case when krt then 3 when evtime is not null then worst else 0 end stage,
coalesce(earlystage=1,false)::int early,(source='hist')::int as prior,
coalesce((dischtime>=e and not death24 and lastfollow>=e-interval 6 hour) or evtime is not null,false)::int as "full",
epoch(evtime-intime)/3600 event_hour,epoch(deathtime-intime)/3600 death_hour,
(gender='M')::int male, coalesce(deathtime between intime and outtime,false)::int icu_death,hospital_expire_flag hosp_death,
epoch(outtime-intime)/86400 icu_days,epoch(dischtime-admittime)/86400 hosp_days,
(outtime<e and not coalesce(deathtime<=outtime,false))::int transfer24,
case when first_careunit like '%MICU/SICU%' then 'Mixed' when first_careunit like '%MICU%' then 'Medical' when first_careunit like '%Neuro%' then 'Neuro' when first_careunit like '%CCU%' or first_careunit like '%CVICU%' then 'Cardiac' when first_careunit like '%SICU%' then 'Surgical' else 'Other' end as unit
from b;
