"""Independent score and calibration check for fixed M3direct. Requires preparatory file and local controlled records."""
from update36 import *
def table(t,**keys):
 for k,v in keys.items():t=t[t[k].eq(v)]
 assert len(t)==1
 return t.iloc[0]
def offset(x,yy):
 b=0.
 for _ in range(20):
  a=expit(x+b)
  if abs(a.sum()-yy.sum())<1e-9:return b
  b+=(yy-a).sum()/np.sum(a*(1.-a))
 raise ValueError('intercept fit')
def slope(x,yy):
 xx=np.column_stack([np.ones(len(x)),x]);b=np.array([0.,1.])
 for _ in range(50):
  z=expit(xx@b)
  if abs(xx.T@(z-yy)).max()<1.e-8:return b[1]
  b+=np.linalg.solve((xx.T*(z*(1-z)))@xx,xx.T@(yy-z))
 raise ValueError('slope fit')
x=logit(p);a0=offset(x[ix],Y[ix]);updated=expit(x[jx]+a0)
check(updated.argsort(),p[jx].argsort())
check(updated,a0*0+expit(x[jx]+brentq(lambda b:np.mean(expit(x[ix]+b))-Y[ix].mean(),-30,30)))
check(expit(x[ix]+a0).mean(),Y[ix].mean())
assert not np.intersect1d(idx[jx],idx[ix]).size
s4=pd.read_csv(V35/'tables/s4_M3direct_update.csv');s3=pd.read_csv(V35/'tables/s3_late_groups.csv').query("tag=='M3direct'")
brows=[];srows=[];rrows=[]
def review_stats(yy,w,th):
 nt=w.sum();tp=yy@w;fp=nt-tp;fn=yy.sum()-tp
 return dict(n=len(yy),events=yy.sum(),review=nt,tp=tp,fp=fp,missed=fn,sensitivity=tp/yy.sum(),ppv=tp/nt,nb=(tp-fp*th/(1-th))/len(yy))
def capmask(score,active,quota):
 if quota==0:return np.zeros(len(score))
 v=score[active];assert quota>0 and quota<=len(v)
 cut=np.partition(v,-quota)[-quota];above=active&(score>cut);equal=active&(score==cut)
 return above+equal*((quota-above.sum())/equal.sum())
def result(part,sm,score,version):
 y=Y[sm];m=M[sm];i=idx[sm];stage=u.visible1.values[i]==1
 all1=np.ones(len(y),bool);groups=dict(all=all1,no_pre=m,visible=~m,visible1=stage,known0=~m&~stage,no_sample=m&c.iloc[i].eq(0).values,late_store=m&c.iloc[i].gt(0).values)
 for name,gg in groups.items():
  yy=y[gg];v=score[gg]
  if not len(yy):continue
  e=sum(yy);lo,hi=wilson(e,len(yy))
  zrow=dict(period=part,version=version,group=name,n=len(yy),events=e,patient_coverage=gg.mean(),event_coverage=e/y.sum(),observed=yy.mean(),observed_lo=lo,observed_hi=hi,predicted=v.mean(),total_gap=e-v.sum(),oe=e/v.sum(),brier=((yy-v)**2).mean(),auc=roc_auc_score(yy,v) if 0<e<len(yy) else np.nan,ap=average_precision_score(yy,v) if e>0 else np.nan,offset=offset(logit(v),yy) if 0<e<len(yy) else np.nan,slope=slope(logit(v),yy) if e>=20 else np.nan)
  if name in ['all','no_pre','visible1','known0'] and part in ['late','latest']:
   prior=table(s4,group=name,version=version) if part=='latest' else table(s3,group=name)
   for k in ['n','events','observed','predicted','oe','brier','auc']:check(zrow[k],prior[k])
  for th in [.05,.1,.15]:
   w=v>=th
   rrows.append(dict(period=part,version=version,group=name,threshold=th,review=w.sum(),tp=yy[w].sum(),fp=(1-yy[w]).sum(),missing=yy[~w].sum(),conditional_nb=(yy[w].sum()-(1-yy[w]).sum()*th/(1-th))/len(yy)))
  brows.append(zrow)
 for th in [.05,.1,.15]:
  flag=score>=th
  for strategy,w in [('score_all',flag),('visible_review_only',flag&~m),('manual_all_unscored',flag|m)]:
   row=review_stats(y,w.astype(float),th)
   check(row['nb'],np.mean(w*(y-th))/(1-th))
   srows.append(dict(period=part,version=version,strategy=strategy,threshold=th,capacity=np.nan,**row))
  # calculated NB scale only valid for all subjects at common action threshold
 if version=='offset':return
 k=int(np.ceil(len(y)*.2)); assert m.sum()<k
 for strategy,w in [('score_all',capmask(score,all1,k)),('visible_review_only',capmask(score,~m,k)),('manual_all_unscored',m+capmask(score,~m,k-m.sum()))]:
  row=review_stats(y,w,0.);row['nb']=np.nan
  check(w.sum(),k)
  srows.append(dict(period=part,version=version,strategy=strategy,threshold=np.nan,capacity=.2,**row))
result('late',np.ones(len(Y),bool),p,'locked')
result('update',ix,p[ix],'locked')
result('latest',jx,p[jx],'locked')
result('latest',jx,updated,'offset')
grp=save(brows,'groups');pol=save(srows,'strategies')
cond=save(rrows,'thresholds')
for part,version in [('late','locked'),('update','locked'),('latest','locked'),('latest','offset')]:
 sub=grp[(grp.period==part)&(grp.version==version)].set_index('group')
 for col in ['n','events','total_gap']:
  check(sub.at['all',col],sub.at['no_pre',col]+sub.at['visible',col]);check(sub.at['no_pre',col],sub.at['late_store',col]+sub.at['no_sample',col])
 old=pol[(pol.period==part)&(pol.version==version)]
 for th in [.05,.10,.15]:
  mm=old[old.threshold==th].set_index('strategy')
  ps=cond[(cond.period==part)&(cond.version==version)&(cond.threshold==th)].set_index('group')
  check(ps.at['all','conditional_nb'],mm.at['score_all','nb'])
  check(ps.at['visible','conditional_nb']*sub.at['visible','n']/sub.at['all','n'],mm.at['visible_review_only','nb'])
  check(mm.at['visible_review_only','tp']+sub.at['no_pre','events'],mm.at['manual_all_unscored','tp'])
  check(mm.at['manual_all_unscored','review']-mm.at['visible_review_only','review'],sub.at['no_pre','n'])
  if part=='late':
   ref=table(pd.read_csv(V35/'tables/s6_late_dca.csv'),tag='M3direct',threshold=th)
   for metric in ['tp','fp','ppv','nb']:check(mm.at['score_all',metric],ref[metric])
print(grp.query("period=='late' or (period=='latest' and version=='offset')")[['period','group','n','events','observed','predicted','total_gap','oe','auc','ap','brier','slope']].round(5).to_string(index=False))
print(pol.query("period=='late' or (period=='latest' and threshold==.1)")[['period','version','strategy','threshold','review','tp','fp','missed','sensitivity','ppv','nb']].round(5).to_string(index=False))
# Independent two-period bootstrap with previous seed to verify analysis, plus new threshold contrasts.
rng=np.random.default_rng(37184);out=[]
def delta(y,score,m,t):
 flag=score>=t;all_w=(flag|m);visible=flag&~m
 net=(y-t)/(1-t)
 return [np.mean((all_w.astype(int)-flag)*net),np.mean((visible.astype(int)-flag)*net)]
def once(i,j,k):
 sh=offset(x[ix][i],Y[ix][i])
 yy=Y[jx][j];m=M[jx][j];v=p[jx][j];up=expit(x[jx][j]+sh)
 vals=[yy.sum()/up.sum(),((yy-up)**2-(yy-v)**2).mean(),(((up>=.1).astype(int)-(v>=.1))*(yy-.1)/.9).mean()]
 vals.extend([sh,up[~m].mean(),yy[~m].sum()/up[~m].sum(),up[m].mean(),yy[m].sum()/up[m].sum(),((up>=.1)*(yy-.1)/.9).mean()])
 vals.extend(delta(yy,up,m,.10))
 nv=~M[k];uy=Y[k];s=p[k]
 vals.extend([uy[nv].sum()/s[nv].sum(),uy[~nv].sum()/s[~nv].sum(),uy[nv].sum()/uy.sum(),nv.mean()])
 for t in [.05,.10,.15]:vals.extend(delta(uy,s,~nv,t))
 return vals
cols=['updated_oe','update_minus_locked_brier','update_minus_locked_nb10','offset','vis_predicted','vis_oe','absent_predicted','absent_oe','updated_nb10','manual_delta10','visible_only_delta10','vis_oe','absent_oe','vis_event_share','vis_coverage','manual_delta05','visible_only_delta05','manual_delta10','visible_only_delta10','manual_delta15','visible_only_delta15']
arr=np.zeros((2001,len(cols)))
arr[0]=once(np.arange(ix.sum()),np.arange(jx.sum()),np.arange(len(Y)))
for z in range(1,len(arr)):
 arr[z]=once(rng.integers(ix.sum(),size=ix.sum()),rng.integers(jx.sum(),size=jx.sum()),rng.integers(len(Y),size=len(Y)))
lo,hi=np.quantile(arr[1:],[.025,.975],axis=0)
intv=save(dict(sample=['latest']*11+['late']*10,metric=cols,estimate=arr[0],lower=lo,upper=hi),'intervals')
ref=pd.read_csv(V35/'tables/s4_M3direct_intervals.csv')
for z in range(3):
 for k in ['estimate','lower','upper']:check(intv.iloc[z][k],ref.iloc[z][k])
for z in intv[intv.metric.str.contains('delta')].itertuples():
 v=pol[pol.period.eq(z.sample)&pol.threshold.eq(int(z.metric[-2:])/100)&pol.version.eq('offset' if z.sample=='latest' else 'locked')].set_index('strategy').nb
 check(z.estimate,v['manual_all_unscored' if z.metric.startswith('manual') else 'visible_review_only']-v.score_all)
print(intv.round(6).to_string(index=False))
