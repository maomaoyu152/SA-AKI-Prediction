from pathlib import Path
import os,sys,subprocess,json,hashlib
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[t]='1'
import numpy as np,pandas as pd
R=Path('v33');P=R/'private';S=R/'tables';Q=R/'qc';G=R/'figs'
for p in [P,S,Q,G]:p.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,'code')
src=Path(os.environ['MIMIC_ROOT'])
def db(label='A'):
 sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'workflow').is_dir())/'workflow'))
 import db_guard
 assert 'v3.1' in (src/'CHANGELOG.txt').read_text(encoding='utf8')[:100]
 c=db_guard.connect('SAAKI_V33_'+label,'MIMIC31',10*1024**3)
 c.execute("set threads=3; set memory_limit='1400MB';set preserve_insertion_order=false;set enable_progress_bar=false")
 for f in Path('private').glob('*.parquet'):
  c.execute(f"create view {f.stem} as from '{f.as_posix()}'")
 return c
def save(d,name):
 a=pd.DataFrame(d)
 assert not set(a.columns)&set('rid subject subject_id stay_id hadm_id charttime storetime intime'.split())
 a.to_csv(S/(name+'.csv'),encoding='utf-8-sig',index=False)
 return a
def seal(tag,checks,files):
 spec=R/(tag+'.json')
 spec.write_text(json.dumps(dict(run='v33-'+tag,checks=[dict(profile=b,csv=f,expected=n) for b,f,n in checks],evidence=['plan.md']+files),ensure_ascii=False),encoding='utf8')
 subprocess.run([sys.executable,'-I',str(next(p for p in Path(__file__).resolve().parents if (p/'workflow').is_dir())/'workflow/qc.py'),'check',str(spec)],check=True)
def check(tag,rows,files,n):
 df=pd.DataFrame(rows,columns=['ref','raw','shown','places','scale'])
 df.to_csv(Q/(tag+'.csv'),index=False)
 seal(tag,[('numbers','qc/'+tag+'.csv',n)],files)
def run(c,sql):return c.execute(sql).df()
def read(k):return pd.read_csv(S/(k+'.csv'))
def export(c,q,k):c.execute(f"copy ({q}) to 'v33/private/{k}.parquet' (format parquet)")
def sqlfile(p):return Path(p).read_text(encoding='utf-8-sig')
