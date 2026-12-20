from pathlib import Path
import json,sys,subprocess
import pandas as pd,numpy as np
from datetime import datetime
R=Path('v32');P=R/'private';S=R/'tables';Q=R/'qc'
for p in [P,Q,S,R/'figs']:p.mkdir(exist_ok=True,parents=True)
def save(rows,stem):
 t=pd.DataFrame(rows);assert not {'rid','subject_id','stay_id','hadm_id','subject','tm'}&set(t.columns)
 t.to_csv(S/(stem+'.csv'),index=False,encoding='utf-8-sig')
 return t
def seal(tag,checks,files):
 desc=R/(tag+'.json')
 desc.write_text(json.dumps(dict(run='v32-'+tag,checks=[dict(profile=k,csv=p,expected=n) for k,p,n in checks],evidence=['plan.md']+files),ensure_ascii=False),encoding='utf8')
 subprocess.run([sys.executable,'-I',str(next(p for p in Path(__file__).resolve().parents if (p/'workflow').is_dir())/'workflow/qc.py'),'check',str(desc)],check=True)
def compare(tag,rows,files,expected):
 pd.DataFrame(rows,columns=['ref','raw','shown','places','scale']).to_csv(Q/(tag+'.csv'),index=False)
 seal(tag,[('numbers','qc/'+tag+'.csv',expected)],files)
if __name__=='__main__':
 q=pd.read_csv(S/'first.csv');z=np.load('private/seq.npz');c=z['counts'];x=z['x'];f=z['first']
 vals=[];d=pd.read_csv('private/cohort.csv');old=pd.read_csv('summary/model_coverage.csv').set_index('feature')
 for i,name in enumerate(z['names']):
  v=q[q.feature==name].set_index('split');r=v.loc['all']
  assert np.allclose(r[['recorded','repeat','different','multi_hour']].astype(float),(v.loc['development',['recorded','repeat','different','multi_hour']].astype(float)+v.loc['temporal',['recorded','repeat','different','multi_hour']].astype(float)))
  j=np.argmax(c[:,:,i]>0,1);val=x[np.arange(len(x)),j,i]
  diff=((~np.isnan(f[:,i]))&(val!=f[:,i])).sum()
  vals.extend([(name+'diff',diff,r.different,0,1),(name+'recorded',(1-old.at[name,'zero'])*len(x),r.recorded,0,1),(name+'multi',((c[:,:,i]>0).sum(1)>=2).sum(),r.multi_hour,0,1)])
 compare('inputs',vals,['inputs32.py','tables/first.csv','tables/blocks.csv'],105)
