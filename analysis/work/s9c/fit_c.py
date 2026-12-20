from pathlib import Path
import sys,os,time,json
os.chdir(Path(__file__).resolve().parent)
w=Path(os.environ.get('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
r=Path('../v331')
tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_S9C_8640/MIMIC31')
tmp.mkdir(exist_ok=True,parents=True)
os.environ['TMP']=os.environ['TEMP']=str(tmp)
sys.path.insert(0,'v33')

from base33 import *
import neural,epochs,trees,fold33
from concurrent.futures import ProcessPoolExecutor,as_completed
tnames=['Dynamic','NoTxStatic']
nnames=['LongDecay']
def dotrees():
 d=fold33.load();xs=trees.space(d);rows=[]
 for key,i,j in list(fold33.jobs(d))[15:16]+list(fold33.jobs(d))[:15]+list(fold33.jobs(d))[16:]:
  y=d.y.values.copy();y[j]=np.nan
  for name in tnames:
   x,feat=xs[name];path=P/f'tree_{key}_{name}.npz';meta=trees.ROOT/f'{key}_{name}'/'result.json'
   if not meta.exists():
    hist,row=trees.task(key,name,x,feat,y,i,j)
    meta.write_text(json.dumps(row),'utf8')
   rows.append(json.loads(meta.read_text('utf8')))
   rec=trees.replay(meta.parent,'final',x,feat,j)
   with np.load(path) as tmp9:assert np.allclose(rec,tmp9['pred'],atol=1e-10,rtol=1e-10)
  print('tree',key,len(rows),flush=True)
 pd.DataFrame(rows).to_csv(S/'tree_selection.csv',index=False)
 return 'tree done'
def fit9(key,i,j,name):
 if name.startswith('Long'):
  if (epochs.L/(key+'_'+name[4:]+'.npz')).exists():return key,name,'cached'
  d=epochs.one((key,i,j,name[4:]))
  return key,name,d['chosen'],round(d['elapsed'],1)
 return neural.work((key,i,j,name))
if __name__=='__main__':
 jobs=list(fold33.jobs(fold33.load()))
 assert len(jobs)==31 and jobs[15][0]=='main'
 jobs=jobs[15:16]+jobs[:15]+jobs[16:]
 with ProcessPoolExecutor(max_workers=5,initializer=neural.setup) as pool:
  tasks=[pool.submit(dotrees)]+[pool.submit(fit9,k,i,j,n) for k,i,j in jobs for n in nnames]
  for a in as_completed(tasks):print(a.result(),flush=True)
