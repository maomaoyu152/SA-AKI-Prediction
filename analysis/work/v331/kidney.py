from orders import *
def run():
 c=conn('Kidney')
 for f in ['s','adm','hx','bmi0','vitals','labs31','proced']:loadv(c,f,W/'private'/(f+'.parquet'))
 for f in ['pairs','order_only']:loadv(c,f)
 c.execute("""create temp table seps as select s.*,cast(null as timestamp) sepsis_at from s
 where stay_id in (select stay_id from pairs where dysfunction is not null or nr_tm is not null);""")
 log('recomputing kidney status independent of sepsis timestamp',c.execute('select count(*) from seps').fetchone())
 c.execute(sqlfile('code/kidney.sql').replace('$KRT',str(const('KRT'))))
 c.execute("""create temp table recover as
 with g as (select *,max(tm) filter(where stg>0 or vstg>0) over(partition by stay_id) lastplus from stage_log where tm<=t),
 a as(select *,coalesce(tm>lastplus and vstg=0 and vis<1.5*rv and vis<rv+.3,false) ok from g where vis is not null)
 select stay_id, countif(ok)>=2 and arg_max(ok,tm) rec,arg_max(vstg,tm)=1 active from a group by 1""")
 save(c,"""select k.* exclude(sepsis_at),coalesce(r.rec,false) recovered,coalesce(r.active,false) active,
 case when lo>hi then 'invalid' when hi<2017 then 'dev' when lo>=2017 then 'test' else 'cross' end era,
 stay_id in (select stay_id from order_only) only_rx
 from kidney k left join recover r using(stay_id)""",'clinical')
 assert not c.execute('select count(*) from kidney where evtime is not null and (evtime<=t or evtime>least(e,dischtime,deathtime))').fetchone()[0]
 log('kidney done')
 c.close()
if __name__=='__main__':run()
