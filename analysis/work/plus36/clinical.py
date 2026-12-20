"""V3.6 clinical branch. Local aggregate exports only. Keep patient data in authorized directories."""
from pathlib import Path
import os,json,shutil,tempfile,hashlib,sys,subprocess
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
W=Path(os.getenv('PLUS_WORK',R.parent))
O=Path(os.getenv('AKI_WORK',str(Path(__file__).resolve().parents[2]/'legacy')))/'private'
U=W/'v331/private'
S=W/'s9c/v33/private'
T=R/'tables'
Q=R/'qc/clinical'
H=pd.Timedelta(hours=1)
A='age male dm hf ht ckd cirrhosis bmi'.split()
OLD='age male bmi ht dm hf cirrhosis v_HR v_SBP v_DBP v_RR v_SpO2 v_Temp l_WBC l_RBC l_PLT l_Hb l_RDW l_AG l_lactate l_SCr l_PT l_PTT l_INR m_albumin m_pressor m_inotrope m_abx m_furosemide m_bicarbonate'.split()
BIN=set(A[1:-1]+OLD[-6:]+'visible1 no_visible_cr early no_stage krt death24 transfer24 hosp_death icu_death y stage2 stage3 hist first week actual verified dispensed limited after_exit no_lab'.split())
FILE=lambda name: T/f'clinical_{name}.csv'
def save(df,name):
    df.to_csv(FILE(name),index=False,encoding='utf-8-sig')
    return df
def read(d,name,**kw):
    return pd.read_parquet(d/(name+'.parquet'),**kw)
def env():
    tmp=(Path(os.environ['SA_AKI_SPILL'])/'SA_AKI_PLUS_CLINICAL/MIMIC31')
    tmp.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(tmp).free>2*1024**3
    with tempfile.TemporaryFile(dir=tmp):pass
    tempfile.tempdir=str(tmp)
    for k in ['TEMP','TMP','TMPDIR']:os.environ[k]=str(tmp)
    for x in [T,Q,R/'report']:x.mkdir(parents=True,exist_ok=True)
def agree(a,b):
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        np.testing.assert_allclose(a.to_numpy(float,na_value=np.nan),b.to_numpy(float,na_value=np.nan),rtol=1e-9,atol=1e-9,equal_nan=True,err_msg=a.name)
    else:
        assert (a.eq(b)|(a.isna()&b.isna())).fillna(False).all(),a.name
def select():
    s=read(O,'stays').merge(read(O,'pat'),on='subject_id',validate='m:1').merge(read(O,'adm'),on=['subject_id','hadm_id'],validate='m:1')
    assert s.stay_id.is_unique and len(s)==94458
    s['age']=s.anchor_age+s.intime.dt.year-s.anchor_year
    s['t']=s.intime+6*H
    g=read(U,'pairs',filters=[('kind','in',list('AVE'))])
    assert (g.ready<=g.t).all() and (g.atime<=g.t).all() and (g.ct<=g.t).all()
    assert (g.atime>=g.t-48*H).all() and g.ct.between(g.atime-72*H,g.atime+24*H).all() and g[['atime','ct']].max(axis=1).ge(g.t-24*H).all()
    agree(g[['atime','ct']].min(axis=1),g.soi)
    timely=g.dysfunction.between(g.soi-48*H,g.soi+24*H)
    agree(timely,g.timely)
    pairs=g[timely].sort_values(['soi','ready','ct','atime','kind']).drop_duplicates('stay_id').copy()
    pairs['index_time']=pairs[['soi','dysfunction']].max(axis=1)
    assert pairs.sofa.ge(2).all() and pairs.index_time.le(pairs.t).all()
    rows=[]
    def step(rule,x,ok,indep=None):
        v=x.loc[ok].copy()
        known=v.observed if 'observed' in v else None
        rows.append(dict(rule=rule,incoming=len(x),excluded=len(x)-len(v),remaining=len(v),unique_people=v.subject_id.nunique(),
                         independent_fail_15424=indep,recorded_outcomes=int(known.sum()) if known is not None else None,
                         recorded_events=int(v.y.sum()) if known is not None else None))
        return v
    a=step('age',s,s.age.between(18,89))
    b=step('alive_icu',a,a.outtime.gt(a.t)&a.dischtime.gt(a.t)&~a.deathtime.le(a.t))
    assert g.stay_id.isin(b.stay_id).all()
    d=step('paired_AVE',b,b.stay_id.isin(g.stay_id))
    m=step('organ_time',d,d.stay_id.isin(pairs.stay_id))
    p=pairs.drop(columns=['t']).merge(read(U,'clinical'),on='stay_id',validate='1:1')
    assert set(m.stay_id)==set(p.stay_id)
    x=p
    for name,bad in [('esrd',p.esrd.gt(0)),('early_krt',p.kt.le(p.t)),('absent_ref',p.base.isna()),
                     ('aki_before_index',p.any_aki.lt(p.index_time)),('severe_by_T',p.any_severe.le(p.t))]:
        x=step(name,x,~bad.loc[x.index],int(bad.sum()))
    x=x.sort_values(['intime','stay_id'])
    y=step('first_per_patient',x,~x.subject_id.duplicated())
    z=step('observed',y,y.observed)
    h=step('dated',z,z.era.isin(['dev','test']))
    assert len(h)==7991 and h.y.sum()==566
    save(pd.DataFrame(rows).convert_dtypes(),'flow')
    for ref,grp in [(read(U,'cohort_local',filters=[('branch','==','S9c')]),y),(read(S,'cohort'),z)]:
        ref=ref.set_index('stay_id').sort_index()
        test=grp.set_index('stay_id').sort_index()
        assert test.index.equals(ref.index)
        for k in set(ref)&set(test):agree(test[k],ref[k])
        agree(test.dysfunction,ref.dtime)
    q=read(S,'cohort')
    assert q.subject_id.is_unique and set(y.subject_id)-set(q.subject_id)==set(y.loc[~y.observed,'subject_id'])
    cross=np.select([q.lo.gt(q.hi),q.hi.lt(2017),q.lo.ge(2017)],['invalid','dev','test'],'cross')
    assert (cross==q.era).all()
    v=y.set_index('stay_id').loc[q.stay_id.tolist()+y.loc[~y.observed,'stay_id'].tolist()].reset_index()
    for col in ['sofa','renal','cardio','cns','hepatic','platelets','respiratory']:
        a=read(U,'organ331',columns=['stay_id',col]).set_index('stay_id')[col]
        if col=='sofa':agree(v.sofa,v.stay_id.map(a))
        else:v[col]=v.stay_id.map(a)
    organs=v[['renal','cardio','cns','hepatic','platelets','respiratory']]
    agree(v.sofa,organs.sum(axis=1))
    v['sofa_nonrenal']=v.sofa-v.renal.fillna(0)
    return q,v
def outcomes(v):
    assert v.subject_id.is_unique
    assert (v.t==v.intime+6*H).all() and (v.e==v.intime+24*H).all()
    agree(v.icu_days,(v.outtime-v.intime)/(24*H))
    agree(v.hosp_days,(v.dischtime-v.admittime)/(24*H))
    agree(v.hosp_death,v.hospital_expire_flag)
    agree(v.icu_death,v.deathtime.between(v.intime,v.outtime))
    agree(v.transfer24,v.outtime.lt(v.e)&~v.deathtime.le(v.outtime))
    agree(v.death24,v.deathtime.le(v.e))
    agree(v.observed,v.follow_n.fillna(0).gt(0)|v.death24|v.kt.notna())
    agree(v.evtime,v[['kt','crtime']].min(axis=1))
    agree(v.y,v.evtime.notna().where(v.observed).astype(float))
    assert v.loc[~v.observed,'y'].isna().all()
    for c in [v.evtime,v.kt,v.crtime]:
        assert (c.isna()|((c>v.t)&(c<=v[['e','dischtime','deathtime']].min(axis=1)))).all()
    v['limited']=v.y.eq(0)&~v.death24&~(v.lastfollow.ge(v.e-6*H)&v.dischtime.ge(v.e))
    agree(v.full,v.observed&~v.limited&~(v.death24&v.y.eq(0)))
    v['after_exit']=v.evtime.gt(v.outtime)
    v['no_lab']=v.follow_n.fillna(0).eq(0)
    v['no_stage']=v.earlystage.isna()
    v['visible1']=v.knownstage.eq(1)
    for i in [2,3]:v[f'stage{i}']=v.stage.eq(i)&v.observed
    for k,n in zip(['hist','week','first'],['hist','week','first']):v[n]=v.source.eq(k)
    for k,n in zip('AVE',['actual','verified','dispensed']):v[n]=v.kind.eq(k)
    v['reference_cr']=v.base
    v['hours_to_event']=(v.evtime-v.t)/H
    v['clean_clock']=v.intime.ge(v.admittime)&v.outtime.le(v.dischtime)
    for k in ['icu_days','hosp_days']:v[k+'_aligned']=v[k].where(v.clean_clock)
    v['follow_n']=v.follow_n.fillna(0)
    v['pre_n']=v.pre_n.fillna(0)
    return v
def comparison(q,v):
    with np.load(S/'seq.npz') as f:
        assert np.array_equal(f['rid'].astype(str),q.rid.astype(str))
        a=pd.concat([q[A].astype(float),pd.DataFrame(f['first'],columns=f['names'].astype(str)).astype(float)],axis=1)
    assert len(a.columns)==43 and len(OLD)==30
    noTx=[c for c in a if not c.startswith('m_')]
    miss30=a[OLD].isna().sum(axis=1)
    miss37=a[noTx].isna().sum(axis=1)
    renal=read(W/'nt34/private','renal').set_index('stay_id').loc[q.stay_id].reset_index()
    agree(renal.stay_id,q.stay_id)
    agree(renal.base,q.base)
    agree(renal.visible1,q.knownstage.eq(1))
    a['no_visible_cr']=renal.no_pre
    a['miss30']=miss30
    a['miss37']=miss37
    ex='reference_cr visible1 early no_stage sofa sofa_nonrenal hist week first actual verified dispensed pre_n follow_n y stage2 stage3 krt death24 transfer24 icu_death hosp_death icu_days hosp_days icu_days_aligned hosp_days_aligned hours_to_event'.split()
    base=v[A+ex].astype(float)
    assert len(a)==v.observed.sum()
    frame=pd.concat([base,a.drop(columns=A)],axis=1)
    for c in ['stage2','stage3','krt']:frame.loc[~v.observed,c]=np.nan
    y=q.y.eq(1)
    l=v.limited.iloc[:len(q)]
    x={'all':q.observed,'dev':q.era.eq('dev'),'late':q.era.eq('test'),'uncertain':~q.era.isin(['dev','test']),
       'dated':q.era.isin(['dev','test']),'event':y,'no_event':~y,'death24':q.death24,'alive24':~q.death24,
       'competing':q.death24&~y,'death_event':q.death24&y,'transfer':q.transfer24.eq(1),'no_transfer':q.transfer24.eq(0),
       'limited':l,'complete_survivor':~l&~y&~q.death24,'unknown':~v.observed,'old30_excluded':miss30.ge(10),
       'old30_retained':miss30.lt(10),'noTx37_excluded':miss37.ge(12),'noTx37_retained':miss37.lt(12),
       'actual_only':q.kind.eq('A'),'verified_order':q.kind.eq('V'),'ed_only':q.kind.eq('E')}
    rows=[]
    for label,m in x.items():
        z=frame.loc[m[m].index]
        if label=='unknown':z=z[base.columns]
        for c in z:
            values=z[c].dropna().to_numpy(float)
            pct=np.quantile(values,[.25,.5,.75]) if len(values) else [np.nan]*3
            val=sum(values) if c in BIN and len(values) else np.nan
            if c in BIN:assert np.isin(values,[0,1]).all()
            rows.append(dict(panel=label,feature=c,total=len(z),missing=len(z)-len(values),nonmissing=len(values),
                            mean=values.mean() if len(values) else np.nan,sd=values.std(ddof=1) if len(values)>1 else np.nan,
                            q25=pct[0],median=pct[1],q75=pct[2],count_one=val))
    tab=save(pd.DataFrame(rows),'baseline')
    smd=[]
    panels=tab.set_index(['panel','feature']).sort_index()
    for pf,pt in [('dev','late'),('no_event','event'),('dated','uncertain'),('old30_retained','old30_excluded'),
                  ('noTx37_retained','noTx37_excluded'),('all','unknown'),('alive24','death24'),('no_transfer','transfer'),
                  ('complete_survivor','limited'),('complete_survivor','competing')]:
        j=panels.loc[pf].join(panels.loc[pt],how='inner',lsuffix='_ref')
        vals=(j['mean']-j.mean_ref)/np.sqrt((j.sd.pow(2)+j.sd_ref.pow(2))/2).replace(0,np.nan)
        for c,value in vals.items():smd.append((pf,pt,c,value))
    save(pd.DataFrame(smd,columns=['ref','group','feature','smd']),'smd')
    save(pd.DataFrame({'item':list(a.columns)[:43],'old30':[c in OLD for c in a.columns[:43]],'noTx37':[c in noTx for c in a.columns[:43]]}),'mapping')
    return x
def strata(q,v,x):
    z=v.copy()
    z['first_infection_before_aki']=~(z.any_aki.le(z.index_time)|z.any_aki.lt(z.ready))
    flags=dict(index_before_icu=z.index_time.lt(z.intime),aki_index_tie=z.any_aki.eq(z.index_time),aki_before_ready=z.any_aki.lt(z.ready),
               strict_sequence=z.first_infection_before_aki,early1=z.earlystage.eq(1),visible1=z.visible1,delayed1=z.earlystage.eq(1)&~z.visible1,
               early0=z.earlystage.eq(0),no_stage=z.no_stage,nonrenal_lt2=z.sofa_nonrenal.lt(2),
               transfer=z.transfer24.eq(1),event_after_exit=z.after_exit,death24=z.death24,death_after_event=z.death24&z.y.eq(1),
               death_no_event=z.death24&z.y.eq(0),exit_hospital=z.dischtime.lt(z.e)&~z.death24,
               last6_lab=z.lastfollow.ge(z.e-6*H)&z.dischtime.ge(z.e)&~z.death24,limited=z.limited,
               live_no_event_complete=z.y.eq(0)&~z.death24&~z.limited,no_lab=z.no_lab,aligned=z.clean_clock,
               icu_longer=z.icu_days.gt(z.hosp_days),icu_precedes_admit=z.intime.lt(z.admittime),icu_ends_later=z.outtime.gt(z.dischtime),
               death_record_after_exit=z.deathtime.gt(z.dischtime)&z.death24,
               death_flag_exit=z.dischtime.lt(z.e)&~z.death24&z.hosp_death.eq(1)&z.y.eq(0),
               expired_no_time=z.hosp_death.eq(1)&z.deathtime.isna(),death_time_only=z.hosp_death.eq(0)&z.deathtime.notna(),
               stage2=z.stage2,stage3=z.stage3,krt=z.krt,cr_only=z.crtime.notna()&~z.krt,krt_only=z.krt&z.crtime.isna(),both=z.krt&z.crtime.notna(),
               procedure=z.ktype.eq('procedure'),running=z.ktype.eq('running'),cross=z.era.eq('cross'),invalid=z.era.eq('invalid'))
    flags.update({c:z[c] for c in ['actual','verified','dispensed','hist','week','first']})
    flags.update({f'unit_{u}':z.unit.eq(u) for u in sorted(z.unit.unique())})
    flags.update({f'event_by_hour_{i}':z.hours_to_event.le(i) for i in range(1,19)})
    rows=[]
    for g in ['all','dev','late','dated','uncertain','unknown']:
        mask=x[g].reindex(z.index,fill_value=False)
        for name,flag in flags.items():
            if g=='unknown' and name in ['limited','death_no_event','live_no_event_complete','stage2','stage3']:continue
            a=z.loc[mask&flag]
            rows.append((g,name,int(mask.sum()),len(a),int(a.y.sum()) if g!='unknown' else None,int(a.hosp_death.sum())))
    save(pd.DataFrame(rows,columns=['panel','criterion','denominator','n','events','hospital_death']).convert_dtypes(),'groups')
def competing(q,x):
    rows=[]
    for panel in ['all','dated','dev','late','uncertain']:
        f=q.loc[x[panel]]
        for rule in ['recorded','death_flag','last_lab']:
            alt=(rule=='death_flag')&f.dischtime.lt(f.e)&~f.death24&f.hosp_death.eq(1)&f.y.eq(0)
            state=np.select([f.y.eq(1),f.death24|alt,(f.dischtime<f.e)&(rule!='last_lab')],[1,2,3],0)
            end=f[['dischtime','e']].min(axis=1) if rule!='last_lab' else f.lastfollow
            end=end.mask(state==1,f.evtime).mask(state==2,f.deathtime).mask(alt,f.dischtime)
            t=(end-f.t)/H
            assert t.gt(0).all() and t.le(18).all()
            tab=pd.crosstab(t,state).reindex(columns=[0,1,2,3],fill_value=0)
            risk=len(f);surv=1.;cum=np.zeros(3)
            for hour in [6,12,18]:
                for point,c1,c2,c3,c4 in tab.loc[(tab.index>hour-6)&(tab.index<=hour)].itertuples(name=None):
                    cum+=surv*np.array([c2,c3,c4])/risk
                    surv*=1-(c2+c3+c4)/risk
                    risk-=c1+c2+c3+c4
                assert abs(cum.sum()+surv-1)<1e-9
                if rule!='last_lab':assert abs(cum[0]-((state==1)&(t<=hour)).mean())<1e-9
                rows.append((panel,rule,hour,len(f),sum(t>=hour),*cum,int(((state==0)&(t<hour)).sum())))
    save(pd.DataFrame(rows,columns=['panel','rule','afterT','initial','at_risk','aki','death','exit_no_death_in_window','n_censored_before']),'competing')
if __name__=='__main__':
    env()
    q,v=select()
    outcomes(v)
    x=comparison(q,v)
    strata(q,v,x)
    competing(q,x)
    print('Cohort, baseline, competing outcomes OK',len(q),int(q.y.sum()))
