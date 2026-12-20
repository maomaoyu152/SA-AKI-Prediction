from pathlib import Path
import os, sys, shutil, tempfile
import duckdb
src=Path(os.environ['MIMIC_ROOT'])
P=Path('private');S=Path('summary')
for d in [P,S,Path('qc'),Path('figs')]:d.mkdir(exist_ok=True)
def start():
 assert 'v3.1' in (src/'CHANGELOG.txt').read_text(encoding='utf8')[:100]
 guard=Path(__file__).resolve().parents[2]/'workflow/db_guard.py'
 if not guard.is_file():raise FileNotFoundError(guard)
 sys.path.insert(0,str(guard.parent));import db_guard
 c=db_guard.connect('SAAKI_extract','MIMIC31',20*1024**3)
 c.execute("set threads=3;set memory_limit='1850MB';set preserve_insertion_order=false;set enable_progress_bar=false")
 for f in P.glob('*.parquet'):
  c.execute(f"create view {f.stem} as from '{f.as_posix()}'")
 return c
