from orders import *
def run():
 c=conn('Pairs')
 for f in ['stopcheck','ind','admin','cultures','organ331','prescriptions','pharmacy','poe','ed']:loadv(c,f)
 loadv(c,'s',W/'private/s.parquet')
 c.execute("""create temp table a as
 select *,case when lo>hi then 'invalid' when hi<2017 then 'dev' when lo>=2017 then 'test' else 'cross' end era
 from s where age between 18 and 89 and outtime>t and dischtime>t and (deathtime is null or deathtime>t);
 create temp table actual as select p.*,a.t,least(ct,atime) soi from admin p join a using(stay_id);
 create temp table aa as select distinct stay_id from actual where ready<=t;
 create temp table stoplist as select subject_id,hadm_id,poe_id,min(stopped) removed from (
 select subject_id,hadm_id,discontinue_of_poe_id poe_id,ordertime stopped
 from poe where discontinue_of_poe_id is not null and transaction_type in ('Change','D/C')
 union all select subject_id,hadm_id,poe_id,dt from stopcheck where confirms_original and typ in ('Change','D/C')
 ) group by 1,2,3;
 create temp table link as
 with drugs as (
 select b.subject_id,b.hadm_id,b.pharmacy_id,b.poe_id,b.tm,b.agent,p.ordertime,p.transaction_type,p.poe_seq
 from prescriptions b left join poe p using(subject_id,hadm_id,poe_id,poe_seq)
 union all select b.subject_id,b.hadm_id,b.pharmacy_id,b.poe_id,b.tm,b.agent,p.ordertime,p.transaction_type,p.poe_seq
 from pharmacy b left join poe p using(subject_id,hadm_id,poe_id))
 select distinct d.subject_id,d.hadm_id,d.tm,d.agent,d.pharmacy_id,d.poe_id,d.ordertime,d.transaction_type,sp.removed,h.entertime,h.verifiedtime,h.frequency,
 coalesce(i.prophylaxis,false) or regexp_matches(d.agent,'proph|peri.?op|pre.?op|surgical.?ppx|prophyl|prev(en)?t|test dose|pl[ae]cebo') as prevent
 from drugs d
 left join stoplist sp on sp.subject_id=d.subject_id and sp.hadm_id=d.hadm_id and sp.poe_id=d.poe_id
 left join ind i on i.subject_id=d.subject_id and i.poe_id=d.poe_id and i.poe_seq=d.poe_seq
 left join pharmacy h on h.subject_id=d.subject_id and h.hadm_id=d.hadm_id and h.pharmacy_id=d.pharmacy_id and h.poe_id is not distinct from d.poe_id and h.tm=d.tm;
 create temp table rx as
 with m as (
 select distinct stay_id,ct,tm atime,least(ct,tm) soi,a.t,d.subject_id,d.poe_id,ordertime,entertime,verifiedtime,removed,transaction_type,prevent,frequency,agent,
 aa.stay_id is null only_rx, 
 coalesce(transaction_type in ('New','Change') and ordertime<=a.t,false) signed_ok,
 coalesce(entertime<=a.t and verifiedtime<=a.t,false) checked_ok,
 (removed is null or removed>a.t) not_revoked
 from a join cultures c using(stay_id) join link d using(subject_id,hadm_id)
 left join aa using(stay_id)
 where d.tm between a.t-interval 48 hour and a.t and not regexp_matches(agent,'ciprodex|graded challenge|placebo|gatifloxacin|^ofloxacin$|clindamycin solution')
 and c.ct between d.tm-interval 72 hour and d.tm+interval 24 hour
 and greatest(c.ct,d.tm)>=a.t-interval 24 hour)
 select *, signed_ok and not_revoked and not prevent s1,
 signed_ok and checked_ok and not_revoked and not prevent s2,
 checked_ok and not_revoked and not prevent and (signed_ok or transaction_type is null) s2f,
 signed_ok and checked_ok and not_revoked and not prevent and transaction_type='New'
   and frequency is not null and not regexp_matches(upper(frequency),'ONCE|X ?1|STAT|OR CALL|PRE.?OP|SURG|PRN|^1 TIME')
   and not regexp_matches(agent,'cefazolin|ancef|cefoxitin|cefotetan|cefuroxime|ciprodex|graded challenge|gatifloxacin|^ofloxacin$|clindamycin solution') s2c
 from m;
 create temp table edar as select distinct a.stay_id,c.ct,d.tm atime,a.t,least(c.ct,d.tm) soi,greatest(c.ct,d.tm) ready
 from a join cultures c using(stay_id) join ed d using(subject_id,hadm_id)
 where d.tm between a.t-interval 48 hour and a.t and c.ct between d.tm-interval 72 hour and d.tm+interval 24 hour
 and greatest(c.ct,d.tm)>=a.t-interval 24 hour;
 """)
 counts=c.execute("""select count(distinct stay_id),count(distinct stay_id) filter(only_rx),count(distinct stay_id) filter(only_rx and signed_ok),count(distinct stay_id) filter(only_rx and signed_ok and not_revoked),count(distinct stay_id) filter(only_rx and s1),count(distinct stay_id) filter(only_rx and s2),count(distinct stay_id) filter(only_rx and s2c),count(distinct stay_id) filter(only_rx and s2f) from rx""").fetchone()
 log('order paired stays, only, signed, retained, s1,s2,s2c,s2f',counts)
 assert counts[:2]==(20307,5667)
 save(c,"""select era,count(distinct stay_id) n_order,count(distinct stay_id) filter(only_rx) order_only,
 count(distinct stay_id) filter(only_rx and signed_ok) signed_by_T,
 count(distinct stay_id) filter(only_rx and signed_ok and not_revoked) not_revoked_by_T,
 count(distinct stay_id) filter(only_rx and s1) s1,count(distinct stay_id) filter(only_rx and s2) s2,
 count(distinct stay_id) filter(only_rx and s2c) s2c,count(distinct stay_id) filter(only_rx and s2f) s2f
 from rx join a using(stay_id) group by 1 order by 1""",'orders_by_era',False)
 save(c,"""select count(distinct stay_id) rx_candidates, count(distinct stay_id) filter(only_rx and s2) supplement,
 count(distinct stay_id) filter(only_rx and s2 and unresolved) gap_on_any,
 count(distinct stay_id) filter(only_rx and s2 and not unresolved) supplement_no_gap,
 count(distinct stay_id) filter(only_rx and s2 and (frequency is null or regexp_matches(upper(frequency),'ONCE|X ?1|STAT|OR CALL|PRE.?OP|SURG|PRN|^1 TIME'))) one_off_or_unknown_any
 from (select r.*, exists(select * from stopcheck k where k.subject_id=r.subject_id and k.poe_id=r.poe_id and k.dt is null) unresolved from rx r)""",'reverse_scope',False)
 c.execute("""create temp table sig as
 select 'A' kind,stay_id,ct,atime,t,soi,ready from actual where ready<=t
 union all select 'F',stay_id,ct,atime,t,soi,ready from actual
 union all select distinct 'R',stay_id,ct,atime,t,soi,greatest(ct,atime,ordertime) from rx where only_rx and s1
 union all select distinct 'V',stay_id,ct,atime,t,soi,greatest(ct,atime,ordertime,entertime,verifiedtime) from rx where only_rx and s2
 union all select distinct 'N',stay_id,ct,atime,t,soi,greatest(ct,atime,ordertime,entertime,verifiedtime) from rx where only_rx and s2c
 union all select distinct 'P',stay_id,ct,atime,t,soi,greatest(ct,atime,ordertime,entertime,verifiedtime) from rx where only_rx and s2f
 union all select distinct 'E',stay_id,ct,atime,t,soi,ready from edar where stay_id not in (select stay_id from aa)
 union all select distinct 'X',stay_id,ct,atime,t,soi,greatest(ct,atime,ordertime,entertime,verifiedtime) from rx where s2;
 create temp table matched as
 select sig.*,o.sofa,o.dysfunction,o.nr_tm,o.nrscore,coalesce(dysfunction between soi-interval 48 hour and soi+interval 24 hour,false) timely,
 coalesce(nr_tm between soi-interval 48 hour and soi+interval 24 hour,false) timely_nr
 from sig left join organ331 o using(stay_id);
 """)
 assert c.execute("select count(*) from matched where kind<>'F' and (ready>t or ct>t or atime>t or ready is null)").fetchone()[0]==0
 save(c,"from matched",'pairs')
 save(c,"select distinct stay_id from rx where only_rx",'order_only')
 save(c,"""select kind,count(distinct stay_id) paired,count(distinct stay_id) filter(timely) eligible_sofa,count(distinct stay_id) filter(timely_nr) eligible_nr from matched group by 1 order by 1""",'pair_sources',False)
 print((O/'pair_sources.csv').read_text())
 log('ED same admission and same subject pairs',c.execute("select count(distinct stay_id) from edar").fetchone())
 c.close()
if __name__=='__main__':run()
