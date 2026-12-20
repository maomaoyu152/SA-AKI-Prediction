-- T = ICU admission + 6 h. Clinical time is separate from evidence availability.
create temp table s as select s.*, a.admittime,a.dischtime,a.deathtime,a.hospital_expire_flag,
 p.gender, p.anchor_age+year(s.intime)-p.anchor_year as age,
 greatest(2008,cast(substr(p.anchor_year_group,1,4) as integer)+year(s.intime)-p.anchor_year) lo,
 least(2022,cast(substr(p.anchor_year_group,8,4) as integer)+year(s.intime)-p.anchor_year) hi,
 s.intime+interval 6 hour as t,s.intime+interval 24 hour as e
 from stays s join pat p using(subject_id) join adm a using(subject_id,hadm_id);
create temp table hx as
select s.stay_id,max((regexp_matches(d.icd_code,'^(E1[0-3]|250)'))::int) dm,max((regexp_matches(d.icd_code,'^(I50|428)'))::int) hf,
 max((regexp_matches(d.icd_code,'^(I1[0-5]|40[1-5])'))::int) ht,max((regexp_matches(d.icd_code,'^(N18|585)'))::int) ckd,
 max((regexp_matches(d.icd_code,'^(K703|K74|5712|5715|5716)'))::int) cirrhosis,
 max((regexp_matches(d.icd_code,'^(N186|5856|Z992|V451|V56)'))::int) esrd
 from s join adm a on s.subject_id=a.subject_id and a.dischtime<s.admittime
 join dx d on a.hadm_id=d.hadm_id and a.subject_id=d.subject_id group by 1;
create temp table bmi0 as select s.stay_id,arg_max(val,dt) bmi,max(dt) bmi_date from s join omr o on o.subject_id=s.subject_id
 where dt<s.admittime::date and dt>=s.admittime::date-365 and val between 10 and 80 group by 1;
create temp table meds as
select s.stay_id,a.starttime as tm,a.storetime as st,itemid,rate,rateuom from infus a join s using(stay_id,subject_id,hadm_id)
 where a.starttime between t-interval 24 hour and t and (amount>0 or rate>0) and statusdescription not in ('Rewritten','Cancelled')
union all
select s.stay_id,charttime,storetime,-1,null,null from s join abx using(subject_id,hadm_id)
 where charttime between t-interval 24 hour and t and event_txt in ('Administered','Started','Delayed Administered','Administered in Other Location')
 and not regexp_matches(lower(medication),'enema|opht|lock|oint|desensitiz|polymyxin-bacitracin|1%|2%|otic|ear drop|eye drop|nebul|citrate|gel|flush|paste|lotion|mouth|vancocin|nasal|topical|cream|ophth|tobra.*drop');
create temp table susp as
with C as (select distinct s.stay_id,c.charttime ct from s join cult c using(subject_id,hadm_id)
 where c.charttime between t-interval 24 hour and t and c.charttime::time<>'00:00'::time and regexp_matches(lower(c.spec_type_desc),'blood culture|urine|sputum|tissue|abscess|peritoneal|pleural|bronch|csf|bile|joint|ascit|tracheal|wound|fluid,other|mini-bal')
 and not regexp_matches(lower(c.spec_type_desc),'mrsa|surveil|screen|serolog|rectal|nares|nasal')),
 a as (select distinct m.stay_id,m.tm atime,greatest(m.st,m.tm) known from meds m join s using(stay_id)
 where (itemid=-1 or itemid in $ABX) and st is not null and m.st<=s.t)
select stay_id,min(least(ct,atime)) soi,min(greatest(known,ct)) paired_at from C join a using(stay_id)
where ct between atime-interval 72 hour and atime+interval 24 hour group by 1;
create temp table candidate as select s.* from s join susp using(stay_id) where age between 18 and 89 and outtime>t and dischtime>t and (deathtime is null or deathtime>t);
create temp table lv as select a.*,s.intime,s.t from labs31 a join candidate s using(stay_id,subject_id,hadm_id)
 where charttime between greatest(admittime,t-interval 24 hour) and t and storetime is not null and storetime<=t;
create temp table cv as select a.*,s.intime,s.t from vitals a join candidate s using(stay_id,subject_id,hadm_id)
 where charttime between greatest(admittime,t-interval 24 hour) and t and storetime is not null and storetime<=t;
create temp table bg as
with gases as (select stay_id,specimen_id,charttime,
 max(valuenum) filter(where itemid=50821 and valuenum between 10 and 750) pa,
 max(valuenum) filter(where itemid=50816 and valuenum between 20 and 100) fio,
 bool_or(specimen='ART.') art from lv where itemid in(52033,50821,50816) group by 1,2,3),
 f as (select g.stay_id,g.charttime,g.specimen_id,g.pa,coalesce(g.fio,arg_max(case when v.valuenum<=1 then 100*v.valuenum else v.valuenum end,v.charttime)) fi
 from gases g left join cv v on g.stay_id=v.stay_id and v.itemid=223835 and v.charttime between g.charttime-interval 2 hour and g.charttime and (v.valuenum between .2 and 1 or v.valuenum between 20 and 100)
 where g.pa is not null and g.art group by g.stay_id,g.charttime,g.specimen_id,g.pa,g.fio)
select f.stay_id,f.charttime,100*pa/fi pf,exists(select 1 from proced x join candidate i using(stay_id)
 where x.stay_id=f.stay_id and itemid in(225792,225794) and x.starttime<=f.charttime and x.endtime>=f.charttime and x.storetime<=i.t) ventilated from f where fi is not null;
create temp table score_changes as
with g as (select stay_id,charttime,sum(x) gcs from (select stay_id,charttime,itemid,min(valuenum) x from cv where itemid in(220739,223900,223901) and valuenum between 1 and 6 group by 1,2,3)
group by 1,2 having count(*)=3),
q as (
 select stay_id,charttime tm,0 org,case when pf<100 and ventilated then 4 when pf<200 and ventilated then 3 when pf<300 then 2 when pf<400 then 1 else 0 end sc from bg
 union all select stay_id,charttime,1,case when valuenum<20 then 4 when valuenum<50 then 3 when valuenum<100 then 2 when valuenum<150 then 1 else 0 end from lv where itemid in(51265,53189) and valuenum between 1 and 2500
 union all select stay_id,charttime,2,case when valuenum>=12 then 4 when valuenum>=6 then 3 when valuenum>=2 then 2 when valuenum>=1.2 then 1 else 0 end from lv where itemid in(50885,53089) and valuenum between 0 and 100
 union all select stay_id,charttime,3,(valuenum<70)::int from cv where itemid in(220052,220181) and valuenum between 10 and 250
 union all select m.stay_id,tm,3,case when itemid in(221906,221289,229617) and rate>.1 or itemid=221662 and rate>15 then 4 when itemid in(221906,221289,229617) or itemid=221662 and rate>5 then 3 else 2 end from meds m join candidate s using(stay_id)
 where itemid in (221906,221289,229617,221662,221653) and st is not null and st<=t and rate>0 and rateuom='mcg/kg/min'
 union all select stay_id,charttime,4,case when gcs<6 then 4 when gcs<10 then 3 when gcs<13 then 2 when gcs<15 then 1 else 0 end from g
 union all select stay_id,charttime,5,case when valuenum>=5 then 4 when valuenum>=3.5 then 3 when valuenum>=2 then 2 when valuenum>=1.2 then 1 else 0 end from lv where itemid in(50912,52546) and valuenum between .1 and 40)
select stay_id,tm,org,max(sc) sc from q group by 1,2,3;
create temp table organs as
with d as (select *,greatest(0,sc-coalesce(max(sc) over(partition by stay_id,org order by tm rows between unbounded preceding and 1 preceding),0)) delta from score_changes),
w as (select *,sum(delta) over(partition by stay_id order by tm) cumul from d)
select stay_id,min(tm) filter(where cumul>=2) dysfunction,max(cumul) sofa,count(distinct org) n_org,
max(sc) filter(where org=0) respiratory,max(sc) filter(where org=1) platelets,max(sc) filter(where org=2) hepatic,max(sc) filter(where org=3) cardio,max(sc) filter(where org=4) cns,max(sc) filter(where org=5) renal
from w group by stay_id;
create temp table seps as
select candidate.*,soi,paired_at,dysfunction,greatest(soi,dysfunction) as sepsis_at,sofa,n_org,respiratory,platelets,hepatic,cardio,cns,renal
from candidate join susp using(stay_id) join organs using(stay_id) where sofa>=2;
