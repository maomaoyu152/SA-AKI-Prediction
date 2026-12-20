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
d=pd.read_parquet(P/'cohort.parquet')
u=pd.read_parquet(r/'private/cohort_local.parquet')
pts=pd.read_parquet(r/'private/clinical.parquet')
v=pd.read_parquet(r/'private/pairs.parquet',columns=['stay_id','kind','timely','nr_tm','sofa','nrscore','timely_nr'])
v=v[v.kind.isin(['A','V','E'])&v.stay_id.isin(d.stay_id)].copy()
vi=v.groupby('stay_id').agg(sofa=('sofa','max'),nrscore=('nrscore','max'),nr_tm=('nr_tm','min'),any_nr=('timely_nr','max'))
d=d.join(vi,on='stay_id',validate='1:1')
assert d.sofa.ge(2).all() and (d.index_time==d[['dtime','soi']].max(axis=1)).all()
timely_nr=((d.nr_tm-d.soi).dt.total_seconds()/3600).between(-48,24)
nr_seq=timely_nr&~(d.any_aki<d[['nr_tm','soi']].max(axis=1))
hasV=d.stay_id.isin(v.loc[v.kind.eq('V')&v.timely,'stay_id'])
rx=d.kind.eq('V');ed=d.kind.eq('E');act=d.kind.eq('A')
tie=d.any_aki.eq(d.index_time);pre=d.any_aki<d.ready
b=d.earlystage.eq(1);vis=d.knownstage.eq(1)
assert np.array_equal(b,d.any_aki<=d.t)
lim=d.full.eq(0)&~d.death24
late_cr=d.lastfollow.ge(d.e-pd.Timedelta(hours=6))
trf=d.transfer24.eq(1)
z=np.load(P/'seq.npz');noscr=np.isnan(z['first'][:,z['names'].tolist().index('l_SCr')])
g=dict(all=d.y.notna(),actual=act,rx=rx,ed=ed,ed_only=ed&~hasV,ed_also_V=ed&hasV,notED=~ed,notEDonly=~(ed&~hasV),nonactual=~act,
  tie=tie,tie_sofa=tie&d.any_aki.eq(d.dtime),before_ready=pre,both_clock=pre&tie,
  exclude_tie=~tie,exclude_before_ready=~pre,exclude_both=~(tie|pre),post_admission=d.index_time>=d.intime,
  nr_below2=d.nrscore.fillna(0)<2,nr_window=timely_nr,nr_window_seq=nr_seq,nr_any=d.any_nr,byT=b,none_by_T=~b,visible1=vis,late_only1=b&~vis,
  no_stage=d.earlystage.isna(),early_assessable=d.earlystage.notna(),noscr=noscr,scr_available=~noscr,transfer=trf,transfer_lim=lim&trf,
  death24=d.death24,deathno=d.death24&d.y.eq(0),survive=~d.death24,lim=lim,late_lab=late_cr,alive_late=late_cr&~d.death24&d.dischtime.ge(d.e),
  stage2=d.stage.eq(2),stage3=d.stage.eq(3),krt=d.krt,cronly=d.crtime.notna()&~d.krt,krtonly=d.krt&d.crtime.isna(),both=d.krt&d.crtime.notna(),
  hist=d.source.eq('hist'),week=d.source.eq('week'),first=d.source.eq('first'))
ch=[]
for key in ['S0','S2','S9g','S9c']:
 h=u[(u.branch==key)&(u.step!='unknown')]
 g[key]=d.stay_id.isin(h.stay_id)
 g['outside_'+key]=~g[key]
 for era in ['all','separated','dev','test']:
  x=d if era=='all' else d[d.step.eq(era) if era=='separated' else d.era.eq(era)]
  m=h if era=='all' else h[h.step.eq(era) if era=='separated' else h.era.eq(era)]
  same=x.merge(m,on=['stay_id','subject_id','y'],suffixes=('','_ref'),validate='1:1')
  added=x[~x.subject_id.isin(m.subject_id)];lost=m[~m.subject_id.isin(x.subject_id)]
  diff=x.subject_id.isin(m.subject_id)&~x.stay_id.isin(m.stay_id)
  ch.append(dict(era=era,ref=key,refn=len(m),refe=int(m.y.sum()),S9c_n=len(x),S9c_e=int(x.y.sum()),net=len(x)-len(m),net_e=int(x.y.sum()-m.y.sum()),common=len(same),common_e=int(same.y.sum()),added=len(added),added_e=int(added.y.sum()),lost=len(lost),lost_e=int(lost.y.sum()),changed_stay=int(diff.sum()),same_stay_changed_index=int((same.index_time!=same.index_time_ref).sum()),cross_to_other_dev=int(x.loc[x.era=='test','subject_id'].isin(h.loc[h.era=='dev','subject_id']).sum())))
mask=pd.DataFrame(g);mask.to_parquet(P/'mask.parquet',index=False)
ch=pd.DataFrame(ch);ch.to_csv(S/'changes.csv',index=False)
rows=[]
for era,flag in dict(all=d.y.notna(),separated=d.step.eq('separated'),dev=d.era.eq('dev'),test=d.era.eq('test'),uncertain=d.step.eq('uncertain')).items():
 for k in mask:
  a=d[mask[k]&flag]
  rows.append(dict(era=era,group=k,n=len(a),events=int(a.y.sum()),risk=a.y.mean(),age=a.age.median(),male=a.male.sum(),ckd=a.ckd.sum(),prior_stage1=a.earlystage.eq(1).sum(),icu_death=a.icu_death.sum(),hosp_death=a.hosp_death.sum(),icu_days_median=a.icu_days.median(),icu_q25=a.icu_days.quantile(.25),icu_q75=a.icu_days.quantile(.75),sofa=a.sofa.median(),sofa_q25=a.sofa.quantile(.25),sofa_q75=a.sofa.quantile(.75),limited=lim[a.index].sum(),krt=a.krt.sum(),transfer=a.transfer24.sum(),death24=a.death24.sum(),tested_last6=late_cr[a.index].sum()))
out=pd.DataFrame(rows);out.to_csv(S/'clinical.csv',index=False)
panel=u.query('branch=="S9c"')
allc=pts[pts.stay_id.isin(panel.stay_id)].merge(panel[['stay_id','step','kind']],on='stay_id',validate='1:1')
assert len(allc)==9756 and len(d)==8640
incl=[]
for key0,flag in [('observed',allc.step!='unknown'),('unobserved',allc.step=='unknown'),('separated',allc.step=='separated'),('uncertain',allc.step=='uncertain')]:
 a=allc[flag];incl.append(dict(group=key0,n=len(a),age_median=a.age.median(),male=a.male.mean(),dm=a.dm.mean(),ckd=a.ckd.mean(),actual=a.kind.eq('A').mean(),stage1=a.earlystage.eq(1).mean(),transfer=a.transfer24.mean(),icu_days_median=a.icu_days.median(),hospital_death=a.hosp_death.mean(),base_first=a.source.eq('first').mean()))
pd.DataFrame(incl).to_csv(S/'observability.csv',index=False)
# Candidate variable distribution only. No data-dependent feature exclusion.
miss=[]
for part,flag in [('all',d.y.notna()),('dev',d.era=='dev'),('late',d.era=='test')]:
 for key in 'age male dm hf ht ckd cirrhosis bmi'.split():
  miss.append((part,key,int(flag.sum()),int(d.loc[flag,key].isna().sum()),d.loc[flag,key].isna().mean()))
 for j,name in enumerate(z['names']):
  val=np.isnan(z['first'][flag.to_numpy(),j])
  miss.append((part,name,int(flag.sum()),int(val.sum()),val.mean()))
pd.DataFrame(miss,columns=['panel','variable','n','missing','rate']).to_csv(S/'missing.csv',index=False)
print(out.query('era=="all"').iloc[:,:4].to_string(index=False))
print(ch.query("era in ['all','test']").to_string(index=False))
print(out.query("group=='all'").round(4).to_string(index=False))
print(pd.DataFrame(incl).round(4).to_string(index=False))
