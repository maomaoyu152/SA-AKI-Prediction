"""Stage 7. Post hoc tests prompted by the new M3direct results and reviewer queries."""
from candidate35 import *
from scipy.optimize import brentq
q=pd.read_parquet(oldP/'cohort.parquet')
mask=pd.read_parquet(oldP/'mask.parquet')
assert np.array_equal(q.stay_id,d.stay_id)
assert np.array_equal(mask['actual'],q.kind.eq('A')) and np.array_equal(mask['krt'],q.kt.notna()) and np.array_equal(mask['death24'],q.death24)
assert mask['nr_window_seq'].sum()==7930 and y[mask['nr_window_seq']].sum()==550
p=pred('late');p={'Dyn_renal':p['Dyn_renal'][0],'Nine_renal':p['Nine_renal'][0],'M3direct':cand('late','M3direct')[0]}
rows=[]
for key in ['nr_window_seq','exclude_both','actual','notED','late_lab']:
 m=mask[key].iloc[te].to_numpy(bool)
 for tag,v in p.items():rows.append(dict(sample=key,tag=tag,**ev.stats(y[te][m],v[m])))
s=save(rows,'s7_extra_masks')
print(s.query("sample=='nr_window_seq'")[['tag','n','events','auc','oe']].round(5).to_string(index=False))
ix=np.where(d.hi.iloc[te].values<=2019)[0];jx=np.where(d.lo.iloc[te].values>=2020)[0]
assert len(ix)==1422 and len(jx)==1062 and not np.intersect1d(ix,jx).size
Y=y[te];yy=Y[jx];yu=Y[ix]
def off(yy,l):
 return brentq(lambda x:expit(x+l).sum()-yy.sum(),-40,40)
z=c.z.iloc[te[jx]];a=p['M3direct'];l=logit(a[ix]);offset=off(yu,l)
v=a[jx];p1=expit(logit(v)+offset)
assert np.all(np.argsort(v)==np.argsort(p1))
r=[]
for name,mm in [('all',np.ones(len(yy),bool)),('no_pre',z.no_pre==1),('visible1',z.visible1==1),('known0',z.no_pre+z.visible1==0)]:
 mm=np.asarray(mm)
 for g,u,shift in [('locked',v,0),('offset',p1,offset)]:
  r.append(dict(group=name,version=g,offset=shift,n=sum(mm),events=sum(yy[mm]),observed=yy[mm].mean(),predicted=u[mm].mean(),oe=yy[mm].sum()/u[mm].sum(),brier=((yy[mm]-u[mm])**2).mean(),auc=roc_auc_score(yy[mm],u[mm])))
print(save(r,'s4_M3direct_update').round(5).to_string(index=False))
def cap20(y,p):
 size=int(np.ceil(len(y)*.20));k=np.partition(p,-size)[-size];ties=(p==k);over=(p>k)
 return (sum(y[over])+sum(y[ties])*(size-over.sum())/ties.sum())/y.sum()
def nb(y,p):return ((p>=.1)*(y-(1-y)/9)).mean()
def g(ib,jb,u):
 sub=yy[jb];base=v[jb];pred1=expit(logit(base)+off(yu[ib],l[ib]))
 return [sub.sum()/pred1.sum(),((sub-pred1)**2-(sub-base)**2).mean(),nb(sub,pred1)-nb(sub,base),cap20(Y[u],a[u])-cap20(Y[u],p['Dyn_renal'][u]),nb(Y[u],a[u])-nb(Y[u],p['Dyn_renal'][u])]
rg=np.random.default_rng(37184)
data=np.array([g(np.arange(1422),np.arange(1062),np.arange(3069))]+[g(rg.integers(1422,size=1422),rg.integers(1062,size=1062),rg.integers(3069,size=3069)) for _ in range(2000)])
assert abs(data[0,0]-yy.sum()/p1.sum())<1e-8 and abs(data[0,3]-14/273)<1e-8
lo,hi=np.quantile(data[1:],[.025,.975],axis=0)
print(save(dict(metric=['updated_oe','update_minus_locked_brier','update_minus_locked_nb10','M3direct_minus_M0_cap20','M3direct_minus_M0_nb10'],sample=['update1062']*3+['late3069']*2,estimate=data[0],lower=lo,upper=hi),'s4_M3direct_intervals').round(6).to_string(index=False))
