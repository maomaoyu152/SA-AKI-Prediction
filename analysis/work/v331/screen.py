from orders import *
# ID, sources (A actual only, V verified only where no A, E same admission ED proxy), time rule, prior stage-1 allowance
branches=[
 ('S0','A','std','strict'),('S1','AR','std','strict'),('S2','AV','std','strict'),
 ('S2N','AN','std','strict'),('S2P','AP','std','strict'),('S2U','AX','std','strict'),
 ('S3','AE','std','strict'),('S4','A','nr','strict'),('S4V','AV','nr','strict'),
 ('S5a','A','soi','strict'),('S5b','A','ready','strict'),
 ('S6','A','std','resolved'),('S7','A','std','wide'),
 ('S9a','AV','std','resolved'),('S9b','AV','std','wide'),
 ('S9c','AVE','std','strict'),('S9d','AVE','std','wide'),
 ('S9e','AV','loose','strict'),('S9f','AVE','loose','wide'),
 ('S9g','AV','loose','wide'),('S9h','AVE','loose','strict'),('S10','F','loose','strict')]
def main():
 c=conn('Cohort')
 for f in ['clinical','pairs']:loadv(c,f)
 c.execute("create temp table st as select * from (values "+','.join(str(z) for z in branches)+") x(branch,src,clk,pr)")
 c.execute("""create temp table pool as
 select st.*,p.*,case when clk='nr' then nr_tm else dysfunction end dtime
 from pairs p join st on contains(st.src,p.kind);
 create temp table screened as
 select *,case when clk='soi' then soi when clk='ready' then greatest(ready,dtime) else greatest(dtime,soi) end as index_time
 from pool where case when clk='nr' then timely_nr when clk='loose' then dysfunction is not null else timely end
 qualify row_number() over(partition by branch,stay_id order by soi,ready,ct,atime,kind)=1;
 create temp table seq0 as
 with b as (
 select u.branch,u.pr,u.kind,u.ct,u.atime,u.ready,u.soi,u.dtime,u.index_time,m.*,
 case when m.esrd>0 then 1 when m.kt<=m.t then 2 when m.base is null then 3
 when m.any_aki<u.index_time and u.pr<>'wide' and (u.pr<>'resolved' or not m.recovered) then 4
 when m.any_severe<=m.t then 5 else 6 end code
 from screened u join clinical m using(stay_id))
 select *,row_number() over(partition by branch,subject_id order by code=6 desc,intime,stay_id) rn from b;
 create temp table fst as
 select *,case when not observed then 'unknown' when era in ('dev','test') then 'separated' else 'uncertain' end step
 from seq0 where code=6 and rn=1;
 create temp table fin as select * from fst where step='separated';""")
 assert c.execute('select count(*) from screened').fetchone()==c.execute('select count(*) from seq0').fetchone()
 assert not c.execute("""select count(*) from seq0 where branch<>'S10' and (ready>t or dtime>t or index_time>t or ready is null or index_time is null)""").fetchone()[0]
 assert not c.execute("""select count(*) from fin where any_severe<=t or kt<=t or base is null or esrd>0 or y is null or (pr='strict' and any_aki<index_time) or (y=1 and not(evtime>t and evtime<=least(dischtime,deathtime,e)))""").fetchone()[0]
 assert c.execute('select count(*)=count(distinct (branch,subject_id)) from fst').fetchone()[0]
 save(c,"""select branch,subject_id,hadm_id,stay_id,intime,t,e,ct,atime,ready,soi,dtime,index_time,kind,only_rx,pr,
 any_aki,any_severe,kt,crtime,evtime,era,step,y,stage,observed,death24,active,recovered from fst order by branch,subject_id""",'cohort_local')
 save(c,"""select branch,stay_id,subject_id,code,kind,only_rx,rn,era,observed,y from seq0""",'steps_local')
 save(c,"""with z as(select branch,count(distinct stay_id) paired from pool group by 1),
 p as(select branch,count(*) organ_timing,count(distinct subject_id) unique_candidates,countif(code>1) after_esrd,countif(code>2) after_krt,
 countif(code>3) after_ref,countif(code>4) after_prior,countif(code>5) after_severe from seq0 group by 1),
 q as(select branch,count(*) clinical_first,countif(not observed) unknown_n,countif(observed) known,sum(y) known_events,
 countif(step='uncertain') uncertain,countif(step='uncertain' and y=1) uncertain_e from fst group by 1),
 f as (select branch,count(*) n,sum(y) events,round(100*avg(y),3) pct,countif(era='dev') dev,countif(era='dev' and y=1) dev_events,
 countif(era='test') late,countif(era='test' and y=1) late_events,countif(index_time<intime) before_icu,
 countif(only_rx) from_order_only,countif(only_rx and y=1) e_order_only,countif(ready>t) uses_future,
 countif(stage=2) stage2,countif(stage=3) stage3,countif(krt and crtime is null) krt_only,countif(active) active_stage1 from fin group by 1)
 select * from z join p using(branch) join q using(branch) join f using(branch) order by branch""",'funnel',False)
 save(c,"""with base as(select * from fin where branch='S0'),grid as (select st.branch,base.*exclude(branch) from st cross join base)
 select coalesce(n.branch,g.branch) branch,
 countif(g.subject_id is null) added,countif(g.subject_id is null and n.y=1) added_e,
 countif(n.subject_id is null) lost,countif(n.subject_id is null and g.y=1) lost_e,
 countif(n.stay_id<>g.stay_id) replaced,countif(n.era<>g.era) migration,
 countif(n.y>g.y) turned_positive,countif(n.y<g.y) turned_negative,
 count(n.subject_id)-count(g.subject_id) delta_n,sum(n.y)-sum(g.y) delta_events,
 countif(n.era='dev' and n.y=1)-countif(g.era='dev' and g.y=1) delta_dev_e,
 countif(n.era='test' and n.y=1)-countif(g.era='test' and g.y=1) delta_late_e
 from grid g full join fin n on g.branch=n.branch and g.subject_id=n.subject_id group by 1 order by 1""",'change',False)
 save(c,"""select branch,case when not only_rx then 'other' else 'order_only' end origin,
 count(*) sofa_ok,countif(code=1) esrd,countif(code=2) krt,countif(code=3) missing_reference,countif(code=4) prior_aki,
 countif(code=5) severe,countif(code=6 and rn>1) repeated,countif(code=6 and rn=1) first_eligible,
 countif(code=6 and rn=1 and not observed) unobserved,countif(code=6 and rn=1 and observed and era not in ('dev','test')) unsplit,
 countif(code=6 and rn=1 and observed and era in ('dev','test')) final_n,
 countif(code=6 and rn=1 and y=1 and era in ('dev','test')) events from seq0 where branch in ('S0','S1','S2','S2N','S9a','S9b')
 group by 1,2 order by 1,2""",'order_attrition',False)
 save(c,"""select branch,kind,era,count(*) n,sum(y) events,round(100*avg(y),3) pct,
 round(avg(age),2) mean_age,round(avg(male),3) male,round(avg(ckd),3) prior_ckd,round(avg(early),3) stage1,
 round(avg(icu_death),3) died_icu,round(avg(hosp_death),3) died_hosp,round(avg(krt::int),3) krt_prop,
 round(avg(case when "full"=0 and not death24 then 1 else 0 end),3) limited,
 countif(ready>t) future_confirm from fin group by 1,2,3 order by 1,2,3""",'by_source',False)
 save(c,"""select branch,kind,era,count(*) n,sum(y) events,countif(f.subject_id not in(select subject_id from fin where branch='S0')) newpatients,
 countif(f.subject_id not in(select subject_id from fin where branch='S0') and y=1) newevents
 from fin f where branch in ('S1','S2','S2N','S3','S9b','S9c','S9d') group by 1,2,3 order by 1,2,3""",'new_patients',False)
 log('candidate flow and paired changes')
 print(c.execute(f"""select branch,clinical_first,known,known_events,n,events,dev,dev_events,late,late_events,added,lost,replaced,delta_events,uses_future
 from {name(O/'funnel.csv')} join {name(O/'change.csv')} using(branch) order by branch""").df().to_string(index=False))
 print((O/'order_attrition.csv').read_text())
 c.close()
if __name__=='__main__':main()
