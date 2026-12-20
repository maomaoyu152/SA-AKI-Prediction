from pathlib import Path
import os,sys,time,json,shutil
D=Path(__file__).resolve().parent
os.chdir(D)
old=D.parent/'s9c';oldP=old/'v33/private'
P=D/'private';S=D/'tables';P.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_NT34/MIMIC31')
tmp.mkdir(exist_ok=True,parents=True);os.environ['TMP']=os.environ['TEMP']=str(tmp)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path[:0]=[str(old/p) for p in ['v33','v32','v31','code']]
import numpy as np,pandas as pd
import fold33,eval33 as ev
fold33.P=oldP
d=fold33.load();y=d.y.to_numpy(float)
tr=np.flatnonzero(d.era=='dev');te=np.flatnonzero(d.era=='test');allidx=np.arange(len(d))
assert len(d)==8640 and y.sum()==609 and len(tr)==4922 and len(te)==3069 and d.subject_id.is_unique
jobs=sorted(fold33.jobs(d),key=lambda x: x[0])
assert jobs[0][0]=='main' and len(jobs)==31
