from base33 import *
from sklearn.model_selection import StratifiedKFold,train_test_split
def load():return pd.read_csv(P/'features.csv',low_memory=False)
def jobs(d):
 y=d.y.values
 for name in ['main','wide']:
  m=d[name]&d.use
  dev=np.where(m&(d.era=='dev'))[0];test=np.where(m&(d.era=='test'))[0]
  assert d.subject_id[m].is_unique and d.hi.iloc[dev].max()<2017<=d.lo.iloc[test].min()
  if name=='main':
   for rep in range(3):
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=7100+rep).split(dev,y[dev])):
     yield f'r{rep}f{f}',dev[a],dev[b]
  yield name,dev,test
def inner(i,y):
 for a,b in StratifiedKFold(3,shuffle=True,random_state=7810).split(i,y[i]):yield i[a],i[b]
def four(i,y):
 fit,z=train_test_split(i,test_size=.4,stratify=y[i],random_state=3100)
 tune,z=train_test_split(z,test_size=.75,stratify=y[z],random_state=3100)
 cal,conf=train_test_split(z,test_size=.5,stratify=y[z],random_state=3100)
 return fit,tune,cal,conf
if __name__=='__main__':
 d=load();y=d.y.values;rows=[];sp=[];gr=[]
 for key,i,j in jobs(d):
  def part(n,x):rows.append(dict(job=key,part=n,n=len(x),e=y[x].sum()))
  part('train',i);part('eval',j)
  for u,v in zip(['fit','tune','cal','conf'],four(i,y)):part(u,v)
  for k,(a,b) in enumerate(inner(i,y)):
   part(f'in{k}',a);part(f'out{k}',b)
   assert len(set(a)|set(b)|set(j))==len(a)+len(b)+len(j)
   sp.extend((key+str(k),int(t)+1,w) for w,index in [('train',a),('valid',b),('test',j)] for t in index)
  gr.append((key,len(i)+len(j),len(np.unique(np.r_[i,j])),0,1))
 p=save(rows,'s5_split')
 print(p[p.job.isin(['main','wide'])].head(17))
 pd.DataFrame(sp,columns=['fold','subject','part']).to_csv(Q/'sp.csv',index=False)
 seal('split',[('split','qc/sp.csv',len(sp))],['fold33.py','train.md','tables/s5_split.csv'])
