from orders import *
def main():
 c=conn('support')
 if not (P/'ind.parquet').is_file():
  save(c,f"""select subject_id,poe_id,poe_seq,
   bool_or(regexp_matches(lower(field_value),'proph[yil]|prophy|prevent|pre.op|peri.op|surg(ical)? (site|prop)|preop|surgical ppx|\\bppx\\b')) prophylaxis
   from {raw('poe_detail')} where lower(field_name) like '%indic%' group by 1,2,3""",'ind')
 loadv(c,'ind')
 log('POE indication',c.execute("select count(*),sum(prophylaxis) from ind").fetchall())
 for f in ['s','cult','infus','abx','meds','labs31','vitals','proced']:
  loadv(c,f,W/'private'/(f+'.parquet'))
 q=sqlfile('code/eligibility.sql').replace('$ABX',str(const('ABX')))
 c.execute("create temp table adult as select *,case when lo>hi then 'invalid' when hi<2017 then 'dev' when lo>=2017 then 'test' else 'cross' end era from s where age between 18 and 89 and outtime>t and dischtime>t and (deathtime is null or deathtime>t)")
 assert c.execute("select count(*) from adult").fetchone()[0]==88266
 a=q.index('create temp table meds');b=q.index('create temp table susp');e=q.index('select stay_id,min(least')
 c.execute(q[a:b].replace('table meds','table drugwide').replace('t-interval 24 hour and t','t-interval 48 hour and e'))
 start=q[q.index('with C as'):e].replace('from meds','from drugwide').replace('t-interval 24 hour and t','t-interval 96 hour and e').replace('m.st<=s.t','m.st<=s.e')
 c.execute("create temp table active as "+start+"""select distinct stay_id,ct,atime,greatest(known,ct) ready from C join a using(stay_id) join adult using(stay_id)
 where ct between atime-interval 72 hour and atime+interval 24 hour and greatest(ct,atime)>=t-interval 24 hour""")
 save(c,'from active','admin')
 assert c.execute('select count(distinct stay_id) from active join adult using(stay_id) where ready<=t').fetchone()[0]==16911
 c.execute("create temp table cs as "+start+" select stay_id,ct from C join adult using(stay_id) where ct<=t")
 save(c,'from cs','cultures')
 c.execute("create temp table candidate as select * from adult where stay_id in (select stay_id from cs union select stay_id from active)")
 log('SOFA records for eligible with cultures, incl historic comparator',c.execute('select count(*) from candidate').fetchone())
 c.execute(q[q.index('create temp table lv'):q.index('create temp table seps')])
 save(c,"""with d as (select *,greatest(0,sc-coalesce(max(sc) over(partition by stay_id,org order by tm rows between unbounded preceding and 1 preceding),0)) delta from score_changes where org<>5),
 w as (select *,sum(delta) over(partition by stay_id order by tm) cumul from d),
 z as (select stay_id,min(tm) filter(where cumul>=2) nr_tm,max(cumul) nrscore from w group by 1)
 select * from organs left join z using(stay_id)""",'organ331')
 log('SOFA recomputed')
 loadv(c,'pharmacy')
 log('pharm-type',c.execute("select proc_type,count(*) n from pharmacy group by 1 order by n desc limit 12").fetchall())
 log('freq',c.execute("select frequency,count(*) n from pharmacy group by 1 order by n desc limit 17").fetchall())
 c.close()
if __name__=='__main__':main()
