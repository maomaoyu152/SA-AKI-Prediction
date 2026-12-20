from candidate35 import *
from sklearn.metrics import roc_auc_score
q=pd.read_parquet(oldP/'cohort.parquet')
assert np.array_equal(q.stay_id,d.stay_id)
with np.load(oldP/'seq.npz') as f:
 assert np.array_equal(f['rid'].astype(str),d.rid.astype(str))
 a=pd.DataFrame(f['first'],columns=f['names'].astype(str)).astype(float)
assert len(a)==8640 and a.v_SpO2.dropna().between(0,100).all()
a=pd.concat([d['age male dm hf ht ckd cirrhosis bmi'.split()].astype(float),a],axis=1)
valid=pd.read_csv(oldP.parent/'tables/missing.csv').query("panel=='all'").set_index('variable')
for k in a:
 assert a[k].isna().sum()==valid.at[k,'missing'],k
old30='age male bmi ht dm hf cirrhosis v_HR v_SBP v_DBP v_RR v_SpO2 v_Temp l_WBC l_RBC l_PLT l_Hb l_RDW l_AG l_lactate l_SCr l_PT l_PTT l_INR m_albumin m_pressor m_inotrope m_abx m_furosemide m_bicarbonate'.split()
new37=[k for k in a if not k.startswith('m_')]
assert len(old30)==30 and len(new37)==37
sets={'all':np.ones(len(d),bool),'dev':d.era.eq('dev'),'late':d.era.eq('test'),'uncertain':~d.era.isin(['dev','test'])}
props={};mis=[];masks={}
for name,cols in [('old30',old30),('noTx37',new37)]:
 cnt=a[cols].isna().sum(axis=1);flag=cnt*10>len(cols)*3
 assert np.array_equal(flag,np.logical_not(np.isfinite(a[cols])).mean(axis=1)>.30)
 masks[name]=flag
 for g,mask in [('retained',~flag),('would_exclude',flag)]:
  mis.append(dict(panel=name,group=g,n=mask.sum(),events=y[mask].sum(),risk=y[mask].mean(),median_age=q.age[mask].median(),male=q.male[mask].mean(),ckd=q.ckd[mask].mean(),no_visible_cr=c.z.no_pre[mask].mean(),transfer=q.transfer24[mask].mean(),death24=q.death24[mask].mean(),mean_missing=cnt[mask].mean(),late_n=mask.iloc[te].sum()))
tab=save(mis,'s7_missing30')
assert tab.groupby('panel').n.sum().eq(8640).all() and tab.groupby('panel').events.sum().eq(609).all()
print(tab.round(4).to_string(index=False))
a['reference_cr']=c.z.base;a['visible1']=c.z.visible1;a['no_visible_cr']=c.z.no_pre
rows=[];sd=[]
def std(w,v):
 w=w.dropna().to_numpy(float);v=v.dropna().to_numpy(float)
 if not len(v)*len(w):return np.nan
 delta=np.sqrt((w.var(ddof=1)+v.var(ddof=1))/2)
 return (w.mean()-v.mean())/delta if delta>0 else np.nan
for k in a:
 for label,ix in sets.items():
  v=a.loc[ix,k];r=v.dropna()
  rows.append(dict(panel=label,feature=k,total=len(v),missing=v.isna().sum(),nonmissing=len(r),mean=r.mean(),sd=r.std(),median=r.median(),q25=r.quantile(.25),q75=r.quantile(.75),count_one=r.sum() if r.isin([0,1]).all() else np.nan))
 sd.append(dict(feature=k,late_minus_dev=std(a[k].iloc[te],a[k].iloc[tr]),**{name+'_excluded_minus_retained':std(a.loc[flag,k],a.loc[~flag,k]) for name,flag in masks.items()}))
bt=save(rows,'s7_baseline');save(sd,'s7_smd')
assert (bt.total==bt.missing+bt.nonmissing).all()
g=bt.pivot(index='feature',columns='panel',values='nonmissing');assert (g['all']==g.dev+g.late+g.uncertain).all()
assert (q.any_aki<q.index_time).sum()==0
not_ready=(q.any_aki==q.index_time)|(q.any_aki<q.ready)
assert sum(~not_ready)==8359 and sum(y[~not_ready])==565
lab=q.lastfollow.ge(q.e-pd.Timedelta(hours=6))&q.dischtime.ge(q.e)
limited=(q.y==0)&~q.death24&~lab
assert limited.sum()==4736 and (q.death24&(q.y==0)).sum()==159
assert (q.kt.notna()&q.crtime.isna()).sum()==132
assert int((q.index_time<q.intime).sum())==1583
prior=q.earlystage.eq(1)&c.z.visible1.eq(0)
assert prior.sum()==77 and sum(y[prior])==24
clin=pd.read_csv(oldP.parent/'tables/clinical.csv').query("era=='all' and group=='all'").iloc[0]
for col,key in zip(['icu_death','hosp_death','death24','transfer24','krt'],['icu_death','hosp_death','death24','transfer','krt']):
 assert sum(q[col])==clin[key]
assert abs(q.icu_days.median()-clin.icu_days_median)<1.e-9
p=pred('late');m0=p['Dyn_renal'][0];gr=p['Nine_renal'][0];m3=cand('late','M3direct')[0]
extra={'all':np.ones(len(q),bool),'survive24':~q.death24,'remain_icu':~q.transfer24&~q.death24,'last6_lab_in_hospital':lab,'strict_sequence':~not_ready,'actual_admin':q.kind.eq('A'),'no_delayed_stage1':~prior,'no_visible_stage1':c.z.visible1.eq(0),'retained_old30':~masks['old30'],'retained_noTx37':~masks['noTx37'],'no_visible_cr':c.z.no_pre.eq(1)}
maskdf=pd.read_parquet(oldP/'mask.parquet')
print('other masks',maskdf.columns.tolist())
if 'stay_id' in maskdf:assert np.array_equal(maskdf.stay_id,q.stay_id)
out=[]
for k,g in extra.items():
 for name,pp in [('Dyn_renal',m0),('Nine_renal',gr),('M3direct',m3)]:
  m=np.asarray(g)[te];yy=y[te][m];ph=pp[m]
  out.append(dict(group=k,tag=name,**ev.stats(yy,ph)))
r=save(out,'s7_restrictions')
print(r[r.tag=='Dyn_renal'][['group','n','events','auc','oe']].round(4).to_string(index=False))
ref=pd.read_csv(T/'s3_late_groups.csv')
for tag,rt in [('Dyn_renal','M0'),('Nine_renal','Nine'),('M3direct','M3direct')]:
 for left,right in [('strict_sequence','no_tie_ready'),('actual_admin','actual'),('no_visible_cr','no_pre')]:
  assert abs(r[(r.group==left)&(r.tag==tag)].auc.item()-ref[(ref.group==right)&(ref.tag==rt)].auc.item())<1.e-9
cf=[]
for sample,mask in sets.items():
 def calc(g):return int(sum(np.asarray(g)[np.array(mask)]))
 for title,g in dict(index_before_ICU=q.index_time<q.intime,prior=q.any_aki<q.index_time,simultaneous=q.any_aki==q.index_time,before_ready=q.any_aki<q.ready,strict_sequence=~not_ready,visible1=c.z.visible1.eq(1),late_stage1=prior,limited=limited,transfer24=q.transfer24,death24=q.death24,icu_death=q.icu_death,hospital_death=q.hosp_death,KRT=q.kt.notna(),stage2=q.stage.eq(2),stage3=q.stage.eq(3)).items():
  cf.append(dict(sample=sample,criterion=title,n_group=calc(g),group_events=calc(np.asarray(g)&(y>0)),denominator=sum(mask)))
save(cf,'s7_clinical_audit')
