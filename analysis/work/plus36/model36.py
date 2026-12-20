"""New comparisons on S9c. Requires the authorized local project; never changes locked models."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from gate import *
from base36 import ev,fold33,lgb,trees,sha
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap
from sklearn.model_selection import train_test_split,StratifiedKFold
from scipy.special import logit,expit
from scipy.optimize import brentq
import pickle
P=R/'private';S=R/'tables'
for sub in [P,S,R/'qc']:sub.mkdir(exist_ok=True,parents=True)
os.chdir(R)
def save(rows,name):
 df=pd.DataFrame(rows)
 assert len(df) and not set(df)&set('stay_id rid intime t hadm_id subject_id admittime evtime'.split())
 df.to_csv(S/(name+'.csv'),index=False,encoding='utf-8-sig')
 return df
ca,cb=train_test_split(tr,test_size=.2,random_state=3641,stratify=y[tr])
def sections():
 yield 'main',tr,te
 for k,m in masks().items():yield k,tr[m[tr]],te[m[te]]
 yield 'CP',ca,np.r_[cb,te]
def complete(x,fill):return np.where(np.isfinite(x),x,fill)
def spline(x,knots):
 new=[x]
 for ix,k in knots.items():
  if len(k)<3:continue
  h=lambda a:np.maximum(x[:,ix]-a,0.)**3
  for a in k[:-2]:
   d=(h(a)-((k[-1]-a)*h(k[-2])-(k[-2]-a)*h(k[-1]))/(k[-1]-k[-2]))/(k[-1]-k[0])**2
   new.append(d[:,None])
 return np.column_stack(new)
def train(X,i,tag):
 assert len(np.unique(i))==len(i)
 x=X[i];fill=np.nanmedian(x,axis=0)
 assert np.isfinite(fill).all()
 z=complete(x,fill)
 if tag in ['Ridge','RCS']:
  knots={}
  if tag=='RCS':
   for k in ['Last_l_SCr','logbase','logratio']:
    ix=names.index(k);knots[ix]=np.unique(np.nanquantile(x[:,ix],[.05,.35,.65,.95]))
  z=spline(z,knots);mu=z.mean(0);sd=z.std(0);sd[sd<1.e-7]=1
  m=LogisticRegression(C=.1,max_iter=2000,tol=1e-9).fit((z-mu)/sd,y[i])
  assert m.n_iter_.max()<2000
  return dict(fill=fill,knots=knots,mu=mu,sd=sd,intercept=m.intercept_[0],coef=m.coef_[0])
 kw=trees.kw('small');kw['num_threads']=1
 m=lgb.train(kw,lgb.Dataset(z,label=y[i]),num_boost_round=144)
 return dict(fill=fill,tree=m.model_to_string())
def score(m,x):
 z=complete(x,m['fill'])
 if 'tree' in m:return lgb.Booster(model_str=m['tree']).predict(z,num_threads=1)
 return expit(((spline(z,m['knots'])-m['mu'])/m['sd'])@m['coef']+m['intercept'])
def run(X,i,j,tag,job):
 assert not np.intersect1d(i,j).size
 oof=np.full(len(y),np.nan)
 for a,b in fold33.inner(i,y):
  assert not np.intersect1d(a,b).size and np.isin(np.r_[a,b],i).all()
  oof[b]=score(train(X,a,tag),X[b])
 assert np.isfinite(oof[i]).all() and np.isnan(oof[j]).all()
 cal=ev.line(y[i],oof[i])
 assert cal[1]>0
 m=train(X,i,tag)
 raw=score(m,X[j]);q=ev.calibrate(cal,raw);p=ev.calibrate(cal,score(m,X[i]))
 file=P/f'{job}_{tag}'
 np.savez(file.with_suffix('.npz'),it=i,io=j,pred=q,fit=p,cal=cal,oof=oof[i],raw=raw)
 with open(file.with_suffix('.pkl'),'wb') as f:pickle.dump((m,cal),f)
 return q,p
def recent():
 src=Path(os.getenv('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
 labs=pd.read_parquet(src/'private/labs31.parquet',filters=[('itemid','in',[50912,52546])],columns='stay_id subject_id charttime storetime valuenum valueuom'.split())
 a=labs.merge(co[['stay_id','subject_id','intime','t','rid']],on=['subject_id','stay_id'],validate='m:1')
 a=a[a.valuenum.between(.1,40)&a.valueuom.eq('mg/dL')&a.charttime.ge(a.intime-pd.Timedelta(days=7))&a.charttime.lt(a.intime)&a.storetime.le(a.t)].copy()
 missing=c.z.no_pre.eq(1).values
 assert a.storetime.le(a.t).all() and a.charttime.le(a.t).all()
 b=a.groupby(['rid','charttime']).valuenum.mean().reset_index().sort_values('charttime').drop_duplicates('rid',keep='last').set_index('rid').reindex(co.rid)
 val=b.valuenum.to_numpy()
 assert np.array_equal(np.isfinite(val),co.wk.notna())
 assert np.allclose(a.groupby('rid').valuenum.size().reindex(co.rid).notna(),co.wk.notna())
 delay=((co.t.values-b.charttime.values)/np.timedelta64(1,'h'))
 assert np.all(delay[missing&np.isfinite(val)]>=6)
 up=np.where(missing,val,c.z['last'].values)
 # Keep the original values, including the unseen flag. Add alternate observed levels.
 x=np.column_stack([X,np.log(up.clip(.1,40)),np.log((up/c.z.base.values).clip(.25,5)),np.log1p(np.where(missing,delay,c.z.lag.values))])
 assert np.array_equal(~np.isfinite(x[:,-3:]).all(1),missing&~np.isfinite(val))
 np.savez(P/'backup_clock.npz',val=val,delay=delay)
 return x
def orig(job):
 with np.load(W/'v35/private/candidates/M3direct'/f'{job}.npz') as a:return {k:a[k] for k in a.files}
def utility(k,score,yy,results):
 for frac in [.05,.1,.2,.3,.4,.5]:
  n=int(np.ceil(len(yy)*frac));v=np.sort(score)[-n];m=score>v;tp=yy[m].sum()+yy[score==v].mean()*(n-m.sum())
  results.append(dict(model=k,frac=frac,n=len(yy),events=sum(yy),review=n,tp=tp,capture=tp/yy.sum(),ppv=tp/n))
def main():
 rows=[];caps=[];spl=[]
 for k,i,j in list(sections())+fulljobs:
  tags=['Ridge','RCS']+(['Direct'] if not k.startswith('u') and k!='main' else [])
  if k=='main':tags.append('Backup')
  for tag in tags:
   pp,ff=run(recent() if tag=='Backup' else X,i,j,tag,k)
   if k!='CP':
    rows.append(dict(job=k,model=tag,fit_auc=auc(y[i],ff),**ev.stats(y[j],pp)))
    if k=='main':utility(tag,pp,y[j],caps)
  if not k.startswith('u'):
   for role,subset in [('train',i),('test',j)]:
    if k=='CP' and role=='test':continue
    spl.extend((k,int(g+1),role) for g in subset)
   if k=='CP':
    for role,subset in [('valid',cb),('test',te)]:spl.extend((k,int(g+1),role) for g in subset)
  print(k,len(rows),flush=True)
 pd.DataFrame(spl,columns=['fold','subject','part']).to_csv(P/'split.csv',index=False)
 main=orig('main');dev=ev.calibrate(main['b'],main['oof'])
 unseen=c.z.no_pre.eq(1).values
 offset=brentq(lambda a:expit(logit(dev[unseen[tr]])+a).mean()-y[tr][unseen[tr]].mean(),-20,20)
 adj=expit(logit(main['pred'])+offset*unseen[te])
 np.savez(P/'main_Offset.npz',it=tr,io=te,pred=adj,offset=offset)
 print('offset for missing',offset)
 with np.load(W/'nt34/private/pred_late.npz') as h:
  for tag,pr in [('Direct',main['pred']),('GRU',h['Nine_renal']),('Simple',h['Simple'])]:utility(tag,pr,y[te],caps)
 save(caps,'cap')
 df=save(rows,'newfits');print(df.query("job=='main'")[['model','auc','ap','oe','slope']])
 # Capacity check within early development only
 arr=[]
 for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=7100).split(tr,y[tr])):
  ix=tr[a];j=tr[b]
  for rate in [.25,.5,.75,1.]:
   sub=ix if rate==1 else train_test_split(ix,train_size=rate,random_state=3650+f,stratify=y[ix])[0]
   m=train(X,sub,'Direct')
   arr.append(dict(fold=f,fraction=rate,nfit=len(sub),events=int(y[sub].sum()),fit=auc(y[sub],score(m,X[sub])),held=auc(y[j],score(m,X[j]))))
 save(arr,'learning')
Q=build()['Direct'];X=Q.to_numpy(float);names=list(Q.columns)
if __name__=='__main__':main()
