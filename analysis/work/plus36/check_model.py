"""Replay and numerical cross-checks. Trusted local work files only."""
from assess import *
from scipy.stats import mannwhitneyu
from scipy.optimize import root
from pathlib import Path
def read(n):return pd.read_csv(S/(n+'.csv'))
perf=read('performance').set_index(['group','model'])
iv=read('intervals').set_index(['group','model','metric'])
cv=read('newfits').set_index(['job','model'])
cp=read('conformal').set_index(['model','nominal'])
sets=read('set_sizes').set_index(['model','nominal','category'])
uti=read('utility').set_index(['group','model','threshold'])
mainmodels=['Direct','GRU','RCS','Ridge']
numbers=[]
def ck(u,v):
 assert abs(u-v)<1e-7,(u,v)
 numbers.append((f'm{len(numbers)}',u,round(float(v),6),6,1))
def verify(pr,idx,row):
 yy=y[idx];a=pr[yy==1];b=pr[yy==0];ck(row.n,len(yy));ck(row.events,len(a))
 ck(mannwhitneyu(a,b).statistic/(len(a)*len(b)),row.auc)
 z=pd.Series(yy,index=pr).groupby(level=0).agg(['sum','size']).iloc[::-1]
 ck((z['sum']*z['sum'].cumsum()/z['size'].cumsum()).sum()/len(a),row.ap)
 ck((np.dot(pr,pr)-2*a.sum()+len(a))/len(yy),row.brier)
 ck(len(a)/pr.sum(),row.oe)
 if np.isfinite(row.slope):
  mat=np.column_stack((np.ones(len(yy)),logit(pr)))
  par=root(lambda b:mat.T@(expit(mat@b)-yy),[0.,1.],tol=1.e-11).x
  ck(par[1],row.slope)
  ck(expit(logit(pr)+row.intercept).sum()/len(yy),yy.mean())
def other_x():
 src=Path(os.getenv('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
 a=pd.read_parquet(src/'private/labs31.parquet',filters=[('itemid','in',[50912,52546])],columns='stay_id charttime storetime valuenum valueuom'.split()).join(co.set_index('stay_id')[['t','intime']],on='stay_id',how='inner')
 m=(a.charttime<a.intime)&(a.t>=a.storetime)&((a.intime-a.charttime).dt.total_seconds()<=604800)&(a.valueuom=='mg/dL')&a.valuenum.between(.1,40)
 a=a[m];a=a[a.charttime==a.groupby('stay_id').charttime.transform('max')]
 v=a.groupby('stay_id').agg({'charttime':'first','valuenum':'mean'}).reindex(co.stay_id)
 lag=(co.t.reset_index(drop=True)-v.charttime.reset_index(drop=True)).dt.total_seconds().to_numpy()/3600
 with np.load(P/'backup_clock.npz') as b:
  assert np.allclose(b['val'],v.valuenum,equal_nan=True) and np.allclose(lag,b['delay'],equal_nan=True)
 unk=c.z.no_pre.eq(1).values
 w=np.where(unk,v.valuenum,c.z['last'])
 return np.c_[X,np.log(w),np.log(np.clip(w/c.z.base,.25,5)),np.log1p(np.where(unk,lag,c.z.lag))]
def replay(tag,k,i,j,x):
 # load only self-generated local models
 with open(P/f'{k}_{tag}.pkl','rb') as f:m,cal=pickle.load(f)
 with np.load(P/f'{k}_{tag}.npz') as z:
  assert np.array_equal(z['io'],j) and np.array_equal(z['it'],i)
  assert np.allclose(np.nanmedian(x[i],axis=0),m['fill'])
  xx=pd.DataFrame(x).fillna(pd.Series(m['fill'])).values
  if 'tree' in m:
   b=lgb.Booster(model_str=m['tree']);raw=b.predict(xx,num_threads=1,raw_score=True)
   assert b.num_trees()==144
  else:
   arr=list(xx.T)
   for ix,t in m['knots'].items():
    assert np.allclose(t,np.unique(np.nanpercentile(x[i,ix],[5,35,65,95])))
    def D(k):return (np.maximum(xx[:,ix]-k,0)**3-np.maximum(xx[:,ix]-t[-1],0)**3)/(t[-1]-k)
    for knot in t[:-2]:arr.append((D(knot)-D(t[-2]))*(t[-1]-knot)/(t[-1]-t[0])**2)
   xx=np.array(arr).T
   assert np.allclose(m['mu'],xx[i].mean(0))
   raw=np.sum((xx-m['mu'])*(m['coef']/m['sd']),axis=1)+m['intercept']
  q=expit(cal[0]+cal[1]*np.clip(raw,logit(1e-10),-logit(1e-10)))
  assert max(abs(q[j]-z['pred']))<1e-8 and max(abs(q[i]-z['fit']))<1e-8
  if k!='CP':verify(q[j],j,cv.loc[k,tag])
  mat=np.c_[np.ones(len(i)),ev.lg(z['oof'])]
  assert np.max(abs(mat.T@(expit(mat@cal)-y[i])))<1e-6
def runcheck():
 x2=other_x()
 for k,i,j in list(sections())+fulljobs:
  assert not np.intersect1d(co.subject_id.iloc[i],co.subject_id.iloc[j]).size
  for t in ['RCS','Ridge']+(['Direct'] if k in ['H','H0','V0','CP'] else ['Backup'] if k=='main' else []):
   replay(t,k,i,j,x2 if t=='Backup' else X)
  if k.startswith('u'):continue
  _,_,pr,ft=bank(k)
  if k=='CP':
   for m,q in pr.items():
    for level in range(750,951,25):
     a,b=[(np.searchsorted(np.sort(q[:len(cb)][y[cb]==l]*s),q[len(cb):]*s,side='right')+1)*1000>(1000-level)*(1+sum(y[cb]==l)) for l,s in [(0,-1),(1,1)]]
     withhit=np.where(y[te],b,a)
     ck(withhit.mean(),cp.loc[m,level/1000].overall)
     for c1,sel in zip(['positive','negative','empty','double'],[b&~a,a&~b,~a&~b,a&b]):
      d1=sets.loc[m,level/1000,c1];ck(sel.sum(),d1.n);ck(y[te][sel].sum(),d1.events)
   continue
  for m,q in pr.items():
   row=perf.loc[k,m];verify(q,j,row)
   if m in ft:ck(auc(y[i],ft[m]),row.train_auc)
   for th in [.05,.1,.15]:
    z=uti.loc[k,m,th]
    ck(z.tp+z.tn+z.fn+z.fp,len(j));ck(z.fn+z.tp,row.events)
    ck(z.tp,np.sum(q[y[j]==1]>=th));ck(z.review,np.sum(q>=th))
   for key in ['auc','ap','brier','oe','capture20']:
    ck(iv.loc[k,m,key].value,row['cap20' if key=='capture20' else key])
  print(k,len(numbers),flush=True)
 a=orig('main');u=c.z.no_pre.to_numpy().astype(bool)
 with np.load(P/'main_Offset.npz') as h:
  ck(expit(ev.lg(a['oof'][u[tr]])*a['b'][1]+a['b'][0]+h['offset']).mean(),y[tr][u[tr]].mean())
  assert np.allclose(expit(logit(a['pred'])+u[te]*h['offset']),h['pred'])
 for r in pd.read_csv(W/'v36/tables/paired36.csv').query("panel=='late' and ref in ['none','Nine','M0','LinearExt']").itertuples():
  mm={'none':'Direct','Nine':'Direct-GRU','M0':'Direct-Dynamic','LinearExt':'Direct-LinearExt'}[r.ref]
  if ('main',mm,r.metric) in iv.index:
   v=iv.loc['main',mm,r.metric];ck(r.estimate,v.value);ck(r.lower,v.lo);ck(r.upper,v.hi)
 qq=R/'qc'
 n=pd.DataFrame(numbers,columns=['ref','raw','shown','places','scale']);n.to_csv(qq/'numbers.csv',index=False)
 h=iv.reset_index()
 t=pd.DataFrame(dict(ref=['i'+str(i) for i in range(len(h))],lower=h.lo,estimate=h.value,upper=h.hi,measure='other'))
 print('intervals beyond',t[~t.estimate.between(t.lower,t.upper)].shape)
 t.to_csv(qq/'bounds.csv',index=False)
 counts=[('split','private/split.csv',len(pd.read_csv(P/'split.csv'))),('interval','qc/bounds.csv',len(t)),('numbers','qc/numbers.csv',len(n))]
 files=['plan.md','gate.py','assess.py','model36.py','check_model.py']+['tables/'+i+'.csv' for i in ('performance intervals utility conformal set_sizes set_profiles cap learning newfits').split()]
 (R/'check_models.json').write_text(json.dumps(dict(run='V36plus-models',checks=[dict(profile=a,csv=b,expected=n) for a,b,n in counts],evidence=files)),encoding='utf8')
 print(counts)
if __name__=='__main__':runcheck()
