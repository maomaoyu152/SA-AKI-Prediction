from orders import *
def run():
 c=conn('reversal')
 for a in ['pharmacy','prescriptions','poe']:loadv(c,a)
 c.execute("""create temp table gaps as select distinct a.subject_id,a.hadm_id,a.poe_id,a.discontinued_by_poe_id stop_id from poe a left join poe b
 on a.subject_id=b.subject_id and a.hadm_id=b.hadm_id and b.poe_id=a.discontinued_by_poe_id
 where a.discontinued_by_poe_id is not null and a.transaction_type in ('New','Change') and b.poe_id is null and a.poe_id in (select poe_id from pharmacy union select poe_id from prescriptions)""")
 if not (P/'stopcheck.parquet').is_file():
  save(c,f"""select g.*,p.ordertime as dt,p.transaction_type as typ,p.hadm_id=g.hadm_id same_hosp,p.discontinue_of_poe_id=g.poe_id confirms_original
  from gaps g left join {raw('poe')} p on p.subject_id=g.subject_id and p.poe_id=g.stop_id""",'stopcheck')
 loadv(c,'stopcheck')
 save(c,"""select coalesce(typ,'unlinked') as action_type,coalesce(same_hosp::int,-1) same_hosp,coalesce(confirms_original::int,-1) confirms_original,
 count(*) n,count(dt) with_time from stopcheck group by 1,2,3""",'order_link',False)
 print((O/'order_link.csv').read_text(),flush=True)
 c.close()
if __name__=='__main__':run()
