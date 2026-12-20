from db import *
from mapping import *
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
c=start()
v=c.execute("""select s.stay_id,s.subject_id,s.age,s.gender,s.outtime,s.intime,s.dischtime,s.t,s.deathtime,
susp.soi is not null infection,seps.stay_id is not null eligible from s left join susp using(stay_id) left join seps using(stay_id)""").df()
k=c.execute("select * from kidney order by subject_id,intime,stay_id").df()
k['death24']=k.death24.astype(int)
k['krt']=k.krt.astype(int)
k['follow_n']=k.follow_n.fillna(0).astype(int)
k['pair7']=k.stay_id.isin(c.execute("select distinct stay_id from stage_log where tm>t and m7 is not null").df().stay_id).astype(int)
k['strict']=((k.pair7==1)|(k.death24==1)|(k.krt==1)).astype(int)
k['esrd_dx']=k.hadm_id.isin(c.execute("select distinct hadm_id from dx where regexp_matches(icd_code,'^(N186|5856|Z992|V451|V56)')").df().hadm_id).astype(int)
k['early']=(k.knownstage==1).astype(float)
k['y_procedure']=(k.crtime.notna()|k.stay_id.isin(c.execute("select distinct k.stay_id from kidney k join proced p using(subject_id,hadm_id) where p.itemid in "+str(KRT)+" and p.starttime>k.t and p.starttime<=least(k.e,k.deathtime,k.dischtime)").df().stay_id)).astype(int)
k.loc[k.knownstage.isna()|~k.stay_id.isin(c.execute('select distinct stay_id from stage_log where tm<=t and vis is not null').df().stay_id),'early']=np.nan
k['era']=np.where(k.lo<=k.hi,k.lo.astype(str)+'-'+k.hi.astype(str),'uncertain')
flow=[]; indep=[]
def add(df,mask,rule,base='all'):
 global cur
 if not flow:cur=df
 old=len(cur)
 valid=set(df.loc[pd.Series(mask,index=df.index).fillna(False),'stay_id'])
 cur=cur[cur.stay_id.isin(valid)]
 flow.append([str(len(flow)+1),old,old-len(cur),len(cur),k[k.stay_id.isin(cur.stay_id)].y.sum() if base!='all' else None,rule])
 indep.append([rule,base,len(df),len(df)-len(valid)])
add(v,v.age.between(18,89),'Aged 18-89')
add(v,v.outtime.gt(v.t)&v.dischtime.gt(v.t)&(v.deathtime.isna()|v.deathtime.gt(v.t)),'Alive and in ICU at hour 6')
add(v,v.infection,'Antibacterial and culture pair')
add(v,v.eligible,'Observed SOFA at least 2')
indep[-1]=['Observed SOFA at least 2','paired_age_stay',flow[-1][1],flow[-1][2]]
assert set(cur.stay_id)==set(k.stay_id)
cur=k
for ok,rule in [(k.esrd==0,'No prior ESKD or maintenance dialysis code'),(k.kt.isna()|k.kt.gt(k.t),'No KRT by hour 6'),(k.base.notna(),'Reference creatinine available'),(k.any_aki.isna()|k.any_aki.ge(k.sepsis_at),'No AKI recorded before sepsis'),(k.any_severe.isna()|k.any_severe.gt(k.t),'No severe AKI by hour 6')]:
 add(k,ok,rule,'sepsis')
add(cur,~cur.subject_id.duplicated(),'First eligible stay per patient','eligible')
a=cur.copy()
add(a,a.observed,'Known endpoint or competing death','first')
dd=cur
for boundary in (2020,2017):
 dev=dd[dd.hi.lt(boundary)&dd.lo.le(dd.hi)]
 test=dd[dd.lo.ge(boundary)&dd.lo.le(dd.hi)]
 if len(dev)>=3000 and len(test)>=1000:break
else:
 dev,test=train_test_split(dd,test_size=.30,random_state=3100);boundary=0
print('boundary',boundary)
add(dd,dd.index.isin(dev.index.union(test.index)),'Separated eras' if boundary else 'Internal split','known')
d=cur.copy()
fit,z=train_test_split(dev,test_size=.4,stratify=dev.y.astype(int),random_state=3100)
tune,z=train_test_split(z,test_size=.75,stratify=z.y.astype(int),random_state=3100)
cal,conf=train_test_split(z,test_size=.5,stratify=z.y.astype(int),random_state=3100)
a['split']=np.where(a.observed,'cross','unknown')
for label,r in zip(('fit','tune','cal','conf','test'),(fit,tune,cal,conf,test)):
 assert r.y.nunique()==2
 a.loc[r.index,'split']=label
d['split']=a.loc[d.index,'split']
d=d.reset_index(drop=True)
d['rid']=np.arange(1,len(d)+1)
cols='split y age male dm hf ht ckd cirrhosis bmi era early prior full y_first y_min stage krt icu_death hosp_death icu_days hosp_days sofa unit death24 base source transfer24 follow_n event_hour y_procedure pair7 strict esrd_dx'.split()
a[cols].to_csv(P/'allfirst.csv',index=False)
a[['stay_id','subject_id','split']].to_csv(P/'firstkey.csv',index=False)
assert d.subject_id.is_unique and d.stay_id.is_unique and d.y.notna().all()
d.y=d.y.astype(int)
d[['rid','stay_id','subject_id','hadm_id','lo','hi','intime','t','evtime']].to_csv(P/'key.csv',index=False)
f=pd.DataFrame(flow,columns=['ref','incoming','excluded','remaining','events','rule'])
print(f.to_string(index=False));f.to_csv(S/'flow.csv',index=False)
pd.DataFrame(indep,columns=['rule','population','n','fail']).to_csv(S/'flow_independent.csv',index=False)
def ctab(frame,keys,path):
 frame.groupby(keys,dropna=False).agg(n=('y','size'),known=('y','count'),events=('y','sum'),krt_n=('krt','sum'),deaths=('death24','sum'),early_n=('early','sum'),median_age=('age','median'),male=('male','mean'),sofa=('sofa','median'),median_cr=('base','median'),transfer=('transfer24','sum'),labs=('follow_n','median')).reset_index().to_csv(S/(path+'.csv'),index=False)
for var in ['split','source','stage','early','unit','era','death24','transfer24']:ctab(a,[var],'allfirst_'+var)
ctab(d,['split','source'],'split_source')
ctab(d,['stage','krt'],'stage_krt')
ctab(d,['early','stage'],'stage_progress')
ctab(d,['split'],'partitions')
ctab(k,[(k.any_severe.le(k.t)&(k.knownstage.fillna(0)<2)).rename('late_prevalent')],'late_prevalent')
c.register('chosen',d[['rid','stay_id']])
c.execute("create temp table idx as select rid,k.* from kidney k join chosen using(stay_id)")
names=list(VITAL)+list(LAB)+list(MED)
rules=pd.DataFrame([(i,j,*LIMITS.get(n,[0.,1.])) for j,(n,items) in enumerate({**VITAL,**LAB,**MED}.items()) for i in items+([-1] if n=='m_abx' else [])],columns=['itemid','j','low','high'])
assert rules.itemid.is_unique
c.register('rules',rules)
c.execute("""create temp table meas as
with temp as (
select rid,itemid,charttime tm,storetime st,intime,t,case when itemid=223761 then (valuenum-32)*5/9 else valuenum end val from idx join vitals using(subject_id,stay_id,hadm_id)
where charttime between intime and t
union all select rid,itemid,charttime,storetime,intime,t,valuenum from idx join labs31 using(subject_id,stay_id,hadm_id) where charttime between intime and t
union all select rid,itemid,tm,st,intime,t,1 from idx join meds using(stay_id) where tm between intime and t)
select rid,j,tm,st,epoch(tm-intime) dur,epoch(greatest(tm,st)-intime) avail, val,st is not null and st<=t ok
from temp join rules using(itemid) where val between low and high""")
c.execute("copy meas to 'private/measure.parquet' (format parquet)")
q=c.execute("select j,count(*) n,sum(ok) available,sum(st is null) no_store,sum(st is not null and not ok) late from meas group by j").df()
q['name']=q.j.map(dict(enumerate(names)));q.sort_values('j').to_csv(S/'timestamps.csv',index=False)
for stem,timecol,where in [('relaxed','dur','true'),('seq','avail','ok')]:
 # Deduplicate re-entered records per clinical time, then sort by availability.
 z=c.execute(f"""with x as (select rid,j,tm,min({timecol}) known,arg_min(val,{timecol} order by val) val from meas where {where} group by 1,2,3)
 select rid-1 i,j,greatest(0,ceil(known/3600)::int-1) b,count(*) n,first(val order by known,tm) f,last(val order by known,tm) v
 from x group by 1,2,3 order by 1,2,3""").df()
 x=np.full((len(d),6,len(names)),np.nan,'f')
 counts=np.zeros(x.shape,'i')
 j=z.i,z.b,z.j
 counts[j]=z.n
 x[j]=z.v
 x[:,:,len(VITAL)+len(LAB):]=np.nan_to_num(x[:,:,len(VITAL)+len(LAB):])
 first=np.full((len(d),len(names)),np.nan,'f')
 g=z.drop_duplicates(['i','j'])
 first[g.i,g.j]=g.f
 first[:,-len(MED):]=x[:,:,-len(MED):].max(1)
 np.savez_compressed(P/(stem+'.npz'),rid=d.rid.to_numpy(),x=x,counts=counts,first=first,names=np.array(names))
d['lab_count']=counts[:,:,len(VITAL):len(VITAL)+len(LAB)].sum((1,2))
d['pressor']=first[:,names.index('m_pressor')].astype(int)
d['miss']=(np.isnan(first).sum(1)+d.bmi.isna().astype(int))/(len(names)+8)
d[['rid']+cols+['lab_count','pressor','miss']].to_csv(P/'cohort.csv',index=False)
print(d.groupby('split').agg(n=('y','size'),events=('y','sum'),y1=('y_first','sum'),y2=('y_min','sum'),miss=('miss','mean')))
print('>30%',sum(d.miss>.30),'per patient median counts',np.median(counts[:,:,:7].sum((1,2))),np.median(d.lab_count))
c.close()
