from pathlib import Path
import os,sys,re,ast,gzip,csv,time
from datetime import datetime
D=Path(__file__).resolve().parent
P=D/'private';P.mkdir(exist_ok=True)
O=D/'tables';O.mkdir(exist_ok=True)
W=Path(os.getenv('SA_V33_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
M=Path(os.environ['MIMIC_ROOT'])
guard=Path(__file__).resolve().parents[2]/'workflow'
sys.path.insert(0,str(guard))
import db_guard
def log(*a):print(datetime.now().strftime('%H:%M:%S'),*a,flush=True)
def sqlfile(a):return (W/a).read_text(encoding='utf-8-sig')
def const(key):
 for f in ['v33/drug33.py','code/mapping.py']:
  for k in ast.parse(sqlfile(f)).body:
   if isinstance(k,ast.Assign) and isinstance(k.targets[0],ast.Name) and k.targets[0].id==key:return ast.literal_eval(k.value)
 raise KeyError(key)
def conn(step):
 assert 'MIMIC-IV v3.1' in (M/'CHANGELOG.txt').read_text(encoding='utf8')[:80]
 c=db_guard.connect('SAAKI_V331_'+step,'MIMIC31',12*1024**3)
 c.execute("set threads=3;set memory_limit='1800MB';set preserve_insertion_order=false; set enable_progress_bar=false")
 import duckdb
 log('DuckDB',duckdb.__version__,'spill',c.execute("select current_setting('temp_directory')").fetchone()[0])
 return c
def name(a):return "'"+a.as_posix()+"'"
def raw(f):
 p=M/'hosp'/f'{f}.csv.gz'
 with gzip.open(p,'rt',encoding='utf-8') as g:
  h=next(csv.reader(g))
 cols={a:('INTEGER' if a in ['subject_id','hadm_id','pharmacy_id','poe_seq'] else 'TIMESTAMP' if a in ['starttime','entertime','verifiedtime','ordertime','stoptime'] else 'VARCHAR') for a in h}
 return f"""read_csv({name(p)},header=true,columns={cols},auto_detect=false,delim=',',quote='"',escape='"',max_line_size=2097152,parallel=false)"""
def save(c,q,f,private=True):
 dst=(P if private else O)/(f+('.parquet' if private else '.csv'))
 tmp=dst.with_suffix('.new')
 fmt='FORMAT PARQUET,COMPRESSION ZSTD' if private else 'FORMAT CSV,HEADER'
 c.execute(f"copy ({q}) to {name(tmp)} ({fmt})")
 tmp.replace(dst)
def loadv(c,f,p=None):
 c.execute(f'create or replace view {f} as from {name(p or (P/(f+".parquet")))}')
def extract():
 c=conn('Orders')
 for f,m in [('pharmacy','medication'),('prescriptions','drug')]:
  if not (P/(f+'.parquet')).exists():
   extra='entertime,verifiedtime,frequency,proc_type' if f=='pharmacy' else 'poe_seq, doses_per_24_hrs'
   log('extracting',f)
   save(c,f"""select subject_id,hadm_id,pharmacy_id,poe_id,starttime tm,lower({m}) agent,route,{extra}
      from {raw(f)} where hadm_id is not null and starttime is not null
      and route in ('IV','PO/NG','PO','ORAL','NG','PB','IM','IV INFUSION','IV BOLUS','IV DRIP','J TUBE','G TUBE')
      and regexp_matches(lower({m}),'{const("NAMES")}') and not regexp_matches(lower({m}),'{const("BAD")}|{const("BAD2")}')""",f)
  loadv(c,f)
  log(f,c.execute(f"select count(*),count(poe_id),count(distinct pharmacy_id) from {f}").fetchone())
 c.execute('create temp table poek as select distinct poe_id from pharmacy where poe_id is not null union select distinct poe_id from prescriptions where poe_id is not null')
 if not (P/'poe.parquet').exists():
  log('extracting poe')
  save(c,f"""select subject_id,hadm_id,poe_id,poe_seq,ordertime,transaction_type,discontinue_of_poe_id,discontinued_by_poe_id
   from {raw('poe')} where poe_id in (select poe_id from poek) or discontinue_of_poe_id in (select poe_id from poek)""",'poe')
 loadv(c,'poe')
 log(c.execute('select transaction_type,count(*),count(ordertime),count(discontinue_of_poe_id),count(discontinued_by_poe_id) from poe group by 1').fetchall())
 log(c.execute('select count(*),count(entertime),count(verifiedtime),countif(entertime>tm),countif(verifiedtime>tm) from pharmacy').fetchall())
 c.close()
if __name__=='__main__':extract()
