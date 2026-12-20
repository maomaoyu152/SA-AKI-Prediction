from check_model import *
import shutil
def cvagg():
 a=pd.read_csv(W/'v35/tables/s2_summary_full.csv').set_index(['sample','tag'])
 b=pd.read_csv(W/'v35/tables/s3_compare.csv').set_index(['sample','tag']).rename(columns={'fit_auc':'fit'})
 cols='fit auc gap ap brier oe slope'.split()
 arr=[]
 for t in mainmodels+['Simple','Dynamic','Static']:
  if t in ['Ridge','RCS']:
   x=cv.reset_index().query('model==@t').copy(); x=x[x.job.str.startswith('u')].rename(columns={'fit_auc':'fit'})
   assert len(x)==15
   x['gap']=x.fit-x.auc;z=x[cols].mean()
  elif t=='Direct':z=b.loc['full','M3direct']
  else:z=a.loc['full',{'GRU':'Nine_renal','Simple':'Simple','Dynamic':'Dyn_renal','Static':'Stat_renal'}[t]]
  assert np.isclose(z.fit-z.auc,z.gap)
  arr.append(dict(model=t,**z[cols].to_dict()))
 print(save(arr,'cv_overview').round(5).to_string(index=False))
def compare():
 shutil.copyfile(W/"v35/tables/s6_late_risk.csv",S/"s6_late_risk.csv")
 i,j,ar,_=bank('main');yy=y[j]
 cvagg()
 curves=[];cal=[];dc=[]
 for m in mainmodels+['Simple']:
  p=ar[m]
  x=pd.Series(yy,index=p).groupby(level=0).agg(['size','sum']).iloc[::-1].cumsum()
  fp=(x['size']-x['sum'])/(len(j)-yy.sum());tp=x['sum']/yy.sum();pr=x['sum']/x['size']
  ck(np.trapezoid(np.r_[0,tp],np.r_[0,fp]) if hasattr(np,'trapezoid') else np.trapz(np.r_[0,tp],np.r_[0,fp]),perf.loc['main',m].auc)
  ck(np.dot(np.diff(np.r_[0,tp]),pr),perf.loc['main',m].ap)
  curves.append([m,0,0,1])
  for g in np.unique(np.r_[np.arange(9,len(x),10),len(x)-1]):
   curves.append([m,fp.iloc[g],tp.iloc[g],pr.iloc[g]])
  for bi,target in enumerate(np.array_split(np.argsort(p),10)):
   cal.append([m,bi+1,len(target),np.mean(p[target]),np.mean(yy[target])])
  for th in np.arange(1,31)/100:
   v=np.mean((p>=th)*(yy-th)/(1-th))
   dc.append([m,th,v,(yy.mean()-th)/(1-th)])
   if th in [.05,.10,.15]:ck(v,uti.loc['main',m,th].NB)
 for a,b,cols in [('curves',curves,'model fpr tpr ppv'),('deciles',cal,'model bin n pred obs'),('nb',dc,'model threshold net all')]:
  save(pd.DataFrame(b,columns=cols.split()),a)
 rows=[]
 no=c.z.no_pre.to_numpy().astype(bool);old=(c.z.lag.values>6)&~no
 v0=masks()['V0']
 assert old[te].sum()==409 and no[te].sum()==242 and (old&v0)[te].sum()==360
 late=v0&co.earlystage.eq(1).values
 assert late[te].sum()==40 and y[te][late[te]].sum()==13
 for g,b in dict(in_icu=~no&~old,pre_icu_only=old,icu_unseen=old|no,unseen=no,V0_delayed=late,V0_pre=old&v0,V0_retro_no1=v0&~late).items():
  for m in ['Direct','GRU','RCS','Backup','Offset']:
   f=b[te];q=ar[m][f];z=yy[f]
   rows.append(dict(group=g,model=m,n=len(q),events=z.sum(),obs=z.mean(),pred=q.mean(),oe=z.sum()/q.sum(),brier=np.mean((z-q)**2),auc=auc(z,q) if z.sum()>=20 else np.nan,ap=ap(z,q) if z.sum()>=20 else np.nan))
 d=save(rows,'clock_groups');print(d[d.model=='Direct'].round(5))
 for m,r in d.groupby('model'):
  parts=r.loc[r.group.isin(['in_icu','pre_icu_only','unseen'])]
  assert parts.n.sum()==3069 and parts.events.sum()==273
  ck((parts['pred']*parts.n).sum()/3069,perf.loc['main',m].predicted)
 for n in ['update36_groups','update36_strategies','ablation36','explain36_dependence','paired36','sensitivity36','original36','eligibility36']:
  shutil.copyfile(W/f'v36/tables/{n}.csv',S/(n+'.csv'))
if __name__=='__main__':compare()
