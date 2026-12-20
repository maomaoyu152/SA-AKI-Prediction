"""Assess calibration and review policies for the fixed M3direct model.

This analysis uses the time periods defined in the V3.5 plan. Its design
followed review of the V3.5 results. The original evaluation covers 3,069
patients. A separate simulation fits a calibration intercept on 1,422
patients and evaluates it in 1,062 later patients. The model stays fixed.

A creatinine result is visible if both sampling and entry occurred by ICU
hour six during this admission. The audit distinguishes historical tests,
delayed reports, missing results and early AKI stage. At thresholds of 5%,
10% and 15%, the policies differ in how they handle patients without a
visible result. At 20% capacity they compare ranking all scores, ranking
visible cases alone and reviewing unscored cases first. Ties share slots
proportionally. The two-sample patient bootstrap uses 2,000 draws, refits
the intercept only in the update sample and compares policies in pairs.
"""
from pathlib import Path
import os
R=Path(__file__).resolve().parent
TMP=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_V36/MIMIC31')
TMP.mkdir(exist_ok=True,parents=True)
os.environ['TMP']=os.environ['TEMP']=str(TMP)
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score
V35=R.parent/'v35';T=R/'tables'; T.mkdir(exist_ok=True)
prior=Path(os.environ.get('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))
def save(rows,name):
 f=pd.DataFrame(rows)
 assert not (set(f)&{'rid','hadm_id','subject_id','stay_id','charttime','storetime','intime'})
 f.to_csv(T/('update36_'+name+'.csv'),encoding='utf-8-sig',index=False)
 return f
def check(x,y):np.testing.assert_allclose(x,y,atol=1.e-8,rtol=1.e-8)
def wilson(k,n):
 z=norm.ppf(.975); r=k/n;h=1+z*z/n;c=r+z*z/2/n;delta=z*np.sqrt(r*(1-r)/n+z*z/4/n**2)
 return (c-delta)/h,(c+delta)/h
q=pd.read_parquet(R.parent/'s9c/v33/private/cohort.parquet')
u=pd.read_parquet(R.parent/'nt34/private/renal.parquet')
assert len(q)==8640 and q.subject_id.is_unique and q.stay_id.is_unique and np.array_equal(q.stay_id,u.stay_id) and np.array_equal(q.rid,u.rid)
assert q.y.sum()==609 and q.base.notna().all()
check(q.base,u.base)
assert (q.evtime.notna()==q.y.eq(1)).all()
assert ((q.crtime.notna()|q.kt.notna())==q.y.eq(1)).all()
A=q.era.eq('dev');B=q.era.eq('test')
idx=np.flatnonzero(B)
with np.load(V35/'private/candidates/M3direct/main.npz') as h:
 assert np.array_equal(h['it'],np.flatnonzero(A)) and np.array_equal(h['io'],idx)
 assert (q.hi[A].max()<2017<=q.lo[B].min()) and not np.intersect1d(h['it'],h['io']).size
 p=h['pred']; check(expit(h['b'][0]+h['b'][1]*logit(h['raw'])),p)
assert p.shape==(3069,) and np.all((p>0)&(p<1))
dev=np.flatnonzero(A)
ix=q.hi.values[idx]<=2019
jx=q.lo.values[idx]>=2020
assert not (ix&jx).any() and (ix.sum(),jx.sum(),np.sum(~(ix|jx)))==(1422,1062,585)
Y=q.y.values[idx];M=u.no_pre.values[idx].astype(bool)
assert (Y[ix].sum(),Y[jx].sum(),Y.sum())==(122,104,273)
assert np.array_equal(u.no_pre.eq(1),u['last'].isna())
assert not (u.visible1.eq(1)&u.no_pre.eq(1)).any()
assert (q.knownstage.eq(1)==u.visible1.eq(1)).all()
assert q.t.eq(q.intime+pd.Timedelta(hours=6)).all()
# Targeted scan of already prepared creatinine observations. No direct database.
l=pd.read_parquet(prior/'private/labs31.parquet',filters=[('itemid','in',[50912,52546])],columns='stay_id subject_id hadm_id charttime storetime valuenum valueuom'.split())
l=l.merge(q['stay_id subject_id hadm_id rid t intime admittime'.split()],on=['subject_id','stay_id'],how='inner',validate='m:1',suffixes=['','_target'])
l=l[l.valuenum.between(.1,40)&l.valueuom.eq('mg/dL')&l.charttime.between(l.intime-pd.Timedelta(days=365),l.t)&(l.charttime.lt(l.intime)|l.hadm_id.eq(l.hadm_id_target))].copy()
l['matches']=l.hadm_id.eq(l.hadm_id_target)&l.charttime.ge(l.admittime)
l['visible']=l.storetime.le(l.t)
def counts(m):return q.rid.map(l.loc[m].groupby('rid').charttime.nunique()).fillna(0).astype(int)
c=counts(l.matches)
vis=counts(l.matches&l.visible)
pending=counts(l.matches&l.storetime.gt(l.t))
lost=counts(l.matches&l.storetime.isna())
no=vis.eq(0)
assert np.array_equal(c,q.pre_n.fillna(0)) and np.array_equal(no,u.no_pre)
assert (c.eq(0)==q.earlystage.isna()).all()
assert (counts(l.matches&l.visible&l.charttime.ge(l.t-pd.Timedelta(hours=48)))==u.n48).all()
assert np.array_equal(no&c.gt(0),no&((pending>0)|(lost>0)))
unlinked=counts(~l.matches&l.visible&l.charttime.ge(l.admittime)&l.charttime.lt(l.intime))
prior_adm=counts(l.visible&l.charttime.lt(l.admittime))
lastday=counts(l.visible&l.charttime.between(l.intime-pd.Timedelta(hours=24),l.intime,inclusive='left'))
lastweek=counts(l.visible&l.charttime.between(l.intime-pd.Timedelta(days=7),l.intime,inclusive='left'))
assert (q.wk.notna()==lastweek.gt(0)).all()
assert ((prior_adm[no]+unlinked[no])>0).all()
# ICU can begin before administrative admission. Compare independent hourly channel.
with np.load(R.parent/'s9c/v33/private/seq.npz') as h:
 assert np.array_equal(h['rid'].astype(str),q.rid.astype(str))
 seqcr=np.isfinite(h['x'][:,:,np.where(h['names'].astype(str)=='l_SCr')[0][0]]).any(1)
post_icu_pre_adm=counts(l.visible&l.charttime.ge(l.intime)&l.charttime.lt(l.admittime))>0
assert np.array_equal(no&seqcr,no&post_icu_pre_adm)
assert (q.t>=q.admittime).all()
assert not (B&no&seqcr).any()
lag=l.loc[l.matches&l.storetime.gt(l.t)]
lag1=q.rid.map(((lag.storetime-lag.t).dt.total_seconds()/60).groupby(lag.rid).min())
medflag=(q.intime-q.admittime).dt.total_seconds()/3600
deathexit=q.death24 | q.transfer24.eq(1)
F=q.follow_n.fillna(0)
last6=q.lastfollow.ge(q.e-pd.Timedelta(hours=6))
rows=[]
for a,i in [('full',q.y.notna()),('dev',A),('late',B),('update',q.index.isin(idx[ix])),('latest',q.index.isin(idx[jx]))]:
 for g,m in [('no_pre',no),('no_sample',no&c.eq(0)),('pending_or_missing_store',no&c.gt(0)),('visible',~no)]:
  k=i&m
  if not k.any():continue
  def n(b):return int((k&b).sum())
  rr=q.y[k].sum()
  lo,hi=wilson(rr,k.sum())
  row=dict(period=a,group=g,n=k.sum(),events=int(rr),risk=rr/k.sum(),risk_lo=lo,risk_hi=hi,Cr_only=n(q.crtime.notna()&q.kt.isna()),KRT_only=n(q.crtime.isna()&q.kt.notna()),both=n(q.crtime.notna()&q.kt.notna()),running_KRT=n(q.ktype.eq('running')),procedure_KRT=n(q.ktype.eq('procedure')),same_adm_sample=n(c.gt(0)),late_store=n(pending.gt(0)),missing_store=n(lost.gt(0)),median_delay_min=(lag1[k].dropna().median() if lag1[k].notna().any() else np.nan),ICU_before_admit=n(q.intime.lt(q.admittime)),ICU_cr=n(seqcr),post_ICU_pre_adm=n(post_icu_pre_adm),hist_source=n(q.source.eq('hist')),wk_source=n(q.source.eq('week')),first_source=n(q.source.eq('first')),any_prior_adm=n(prior_adm.gt(0)),any_unlinked_since_admission=n(unlinked.gt(0)),any_pre_ICU_24h=n(lastday.gt(0)),any_pre_ICU_7d=n(lastweek.gt(0)),median_prior_reference=q.base[k].median(),median_admit_to_ICU_hours=medflag[k].median(),follow0=n(F==0),follow1=n(F==1),follow2plus=n(F>=2),late_lab=n(last6),death_or_transfer=n(deathexit),ckd=n(q.ckd.eq(1)),Cr_evidence_at_most_one_follow=n((F<=1)&q.crtime.notna()))
  assert row['Cr_only']+row['KRT_only']+row['both']==rr
  assert row['follow0']+row['follow1']+row['follow2plus']==k.sum()
  assert row['running_KRT']+row['procedure_KRT']==row['KRT_only']+row['both']
  assert row['hist_source']+row['wk_source']+row['first_source']==k.sum()
  if g=='no_sample': assert row['Cr_evidence_at_most_one_follow']==0
  rows.append(row)
g=save(rows,'causes')
print(g.query("period in ['dev','late','full']").to_string(index=False),flush=True)
