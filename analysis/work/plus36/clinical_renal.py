"""Second extraction route within the approved V3.6 inputs. No patient-level exports."""
from clinical import *
from statistics import median,fmean
from collections import defaultdict
from datetime import timedelta
def renal(v):
    # Same-admission KRT evidence can originate from another ICU stay in this admission.
    index=v[['subject_id','hadm_id','stay_id','admittime','e','deathtime','dischtime','t','intime']]
    pp=read(O,'proced',filters=[('itemid','in',[225441,225802,225803,225805,225809,225955])])
    pp=pp[pp.statusdescription.isin(['FinishedRunning','Stopped','Paused'])].rename(columns={'starttime':'charttime'})
    vs=read(O,'vitals',filters=[('itemid','in',[224154,226457,226499,227290])])
    vs=vs[vs.itemid.eq(227290)|vs.valuenum.gt(0)]
    cols=['subject_id','hadm_id','charttime']
    kr=pd.concat([pp[cols],vs[cols]]).merge(index,on=cols[:2],validate='m:1')
    kr=kr[kr.charttime.between(kr.admittime,kr[['e','deathtime','dischtime']].min(axis=1))]
    agree(v.kt,v.stay_id.map(kr.groupby('stay_id').charttime.min()))
    labs=read(O,'labs31',filters=[('itemid','in',[50912,52546])])
    labs=labs[labs.valueuom.eq('mg/dL')&labs.valuenum.between(.1,40)&labs.stay_id.isin(v.stay_id)]
    data=defaultdict(list)
    for sid,had,tm,st,cr in labs[['stay_id','hadm_id','charttime','storetime','valuenum']].itertuples(index=False,name=None):
        data[sid].append((None if pd.isna(had) else int(had),tm.to_pydatetime(),st.to_pydatetime() if pd.notna(st) else None,cr))
    adm=read(O,'adm',columns=['subject_id','admittime','dischtime'])
    admissions=defaultdict(list)
    for p,u,w in adm.loc[adm.subject_id.isin(v.subject_id)].itertuples(index=False,name=None):
        admissions[p].append((u.to_pydatetime(),w.to_pydatetime()))
    day=timedelta(days=1)
    out=[]
    for row in index.itertuples(index=False):
        t,i,b=row.t.to_pydatetime(),row.intime.to_pydatetime(),row.admittime.to_pydatetime()
        stop=min(d.to_pydatetime() for d in (row.e,row.deathtime,row.dischtime) if pd.notna(d))
        values=defaultdict(list)
        for h,tm,st,cr in data[row.stay_id]:
            if i-365*day<=tm<=stop and (tm<i or h==row.hadm_id):
                values[tm].append((h,cr,st and st<=t))
        daily=defaultdict(list)
        wk=[];fst=[];seq=[];visible=[]
        for tm,entries in sorted(values.items()):
            known=[cr for h,cr,ok in entries if ok]
            if known:
                val=fmean(known)
                if tm<=i-8*day and all(h is None for h,_,_ in entries) and not any(j<=tm<=k for j,k in admissions[row.subject_id]):
                    daily[tm.date()].append(val)
                if i-7*day<=tm<i:wk.append(val)
                if i<=tm<=t:fst.append((tm,val))
            if tm>=b and any(h==row.hadm_id for h,_,_ in entries):
                seq.append((tm,fmean(cr for _,cr,_ in entries)))
                if known:visible.append((tm,val))
        hist=median(median(z) for z in daily.values()) if len(daily)>=2 else None
        recent=min(wk,default=None)
        first=fst[0][1] if fst else None
        nad=min((z for _,z in fst),default=None)
        def stage(series):
            dy=[];active_until=None
            for j,(tm,cr) in enumerate(series):
                last7=[c for ts,c in series[:j] if ts>=tm-7*day]
                last2=[c for ts,c in series[:j] if ts>=tm-2*day]
                inc=cr+1e-8>=min(1.5*min(last7,default=np.inf),.3+min(last2,default=np.inf))
                if inc:active_until=tm+7*day
                active=bool(active_until and active_until>=tm)
                ref=hist or (recent if tm>=i else None) or (first if fst and fst[0][0]<=tm else None) or min(last7,default=np.inf)
                lev=0
                if active:
                    if cr+1e-8>=3*ref or cr>=4:lev=3
                    elif cr+1e-8>=2*ref:lev=2
                    elif inc or cr>=1.5*ref:lev=1
                dy.append((tm,cr,lev,active))
            return dy
        seq2=stage(seq)
        pre=[x for x in seq2 if x[0]<=t]
        post=[x for x in seq2 if x[0]>t]
        def check(ref,require=True):
            return any((acute or not require) and (x>=4 or x+1e-8>=2*ref) for _,x,_,acute in post) if ref else False
        out.append(dict(h=hist,wk=recent,fst=first,nad=nad,base=hist or recent or first,
                     any_aki=next((tm for tm,_,k,_ in seq2 if k>0),None),
                     any_severe=next((tm for tm,_,k,_ in seq2 if k>=2),None),
                     crtime=next((tm for tm,_,k,_ in post if k>=2),None),
                     worst=max((x[2] for x in post),default=None),earlystage=max((x[2] for x in pre),default=None),
                     visible=max((x[2] for x in stage(visible)),default=0),pre_n=len(pre),follow_n=len(post),
                     lastfollow=post[-1][0] if post else None,fst_positive=check(first),min_positive=check(nad),proxy=check(nad,False)))
    a=pd.DataFrame(out)
    for c in set(a)&set(v):agree(v[c],a[c])
    agree(v.knownstage.fillna(0),a.visible)
    agree(v.stage,pd.Series(np.select([v.kt.notna(),a.crtime.notna()],[3,a.worst],0)))
    for dest,src in [('y_first','fst_positive'),('y_min','min_positive'),('proxy_min','proxy')]:
        r=(a[src]|v.kt.notna()).astype(float).where(a.fst.notna()&v.observed)
        if dest!='proxy_min':agree(v[dest],r)
        else:
            agree((v.old_proxy.eq(True)|v.krt).astype(float).where(r.notna()),r)
            v[dest]=r
    return v
def urine(v):
    idx=v[['stay_id','subject_id','hadm_id','intime','t']]
    mass=read(O,'vitals',filters=[('itemid','in',[226512,224639])]).merge(idx,on=['stay_id','subject_id','hadm_id'],validate='m:1')
    mass=mass[mass.valueuom.eq('kg')&mass.valuenum.between(25,300)&mass.charttime.between(mass.intime,mass.t)&mass.storetime.le(mass.t)]
    w=mass.groupby('stay_id').valuenum.agg(['median','max','min'])
    valid=w.loc[w['max']/w['min']<=1.10,'median']
    raw=read(W/'s9c_renal/private','outputs_S9c')
    raw=raw.merge(v[['stay_id','kt','outtime','e','intime','deathtime','dischtime','t']],on='stay_id',validate='m:1')
    assert raw.tm.between(raw.intime,raw[['outtime','e','deathtime','dischtime']].min(axis=1)).all()
    assert (raw.before_kt==(raw.kt.isna()|raw.tm.lt(raw.kt))).all()
    assert raw.valueuom.str.lower().eq('ml').all()
    raw['isfoley']=raw.itemid.eq(226559)
    only=raw.groupby('stay_id').isfoley.all()
    src=raw[raw.stay_id.isin(only[only].index)&raw.stay_id.isin(valid.index)&raw.before_kt]
    audit=defaultdict(set)
    for sid,frames in src.groupby('stay_id'):
        sub=frames.groupby('tm',sort=True).ml.agg(['size','first'])
        a=sub['first'].where(sub['size'].eq(1)&sub['first'].between(0,2000)).to_numpy()
        h=sub.index
        for j in range(12,len(a)):
            if h[j]<=frames.t.iloc[0] or not ((h[j-11:j+1]-h[j-12:j])==H).all():continue
            x=a[j-11:j+1]
            if not np.isfinite(x).all():continue
            m=valid.loc[sid]
            audit['assessable'].add(sid)
            if x.sum()<6*m:audit['low12'].add(sid)
            if x.max()<.5*m:audit['every_hour_low'].add(sid)
            if x.max()==0:audit['anuric'].add(sid)
            if h[j-12]>=frames.t.iloc[0]:
                audit['post6_assessable'].add(sid)
                if x.sum()<6*m:audit['post6_low'].add(sid)
    u=pd.DataFrame({k:v.stay_id.isin(audit[k]) for k in ['assessable','low12','every_hour_low','anuric','post6_assessable','post6_low']})
    u['weight']=v.stay_id.isin(w.index)
    u['weight_consistent']=v.stay_id.isin(valid.index)
    u['foley_only']=v.stay_id.isin(only[only].index)
    u['assessable_legacy']=u.assessable&v.y.eq(1)
    u['both_pos']=u.low12&v.y.eq(1)
    u['uo_only']=u.low12&v.y.eq(0)
    u['uo_only_every_hour']=u.every_hour_low&v.y.eq(0)
    u['uo_unknown']=u.low12&~v.observed
    u['union_pos']=u.assessable&(u.low12|v.y.eq(1))
    u['post6_only']=u.post6_low&v.y.eq(0)
    u['post6_known_event']=u.post6_assessable&v.y.eq(1)
    u['post6_both']=u.post6_low&v.y.eq(1)
    u['post6_union']=u.post6_assessable&(u.post6_low|v.y.eq(1))
    u['post6_unknown']=u.post6_low&~v.observed
    return u
def counts(v,u):
    m=v.observed
    panels={'full':m,'separated':m&v.era.isin(['dev','test']),'dev':m&v.era.eq('dev'),'test':m&v.era.eq('test'),'uncertain':m&~v.era.isin(['dev','test']),'unknown':~m}
    g=[];b=[]
    for label,mask in panels.items():
        sub=v[mask]
        z=dict(pop=label,n=len(sub),observed=int(sub.observed.sum()),events=int(sub.y.sum()) if label!='unknown' else None,**u[mask].sum().to_dict())
        if label=='unknown':
            for k in ['union_pos','post6_union','post6_both','both_pos','assessable_legacy','uo_only','uo_only_every_hour','post6_only','post6_known_event']:z[k]=None
        g.append(z)
        if label=='unknown':continue
        a=sub[sub.fst.notna()]
        vals=dict(pop=label,n=len(sub),events=int(sub.y.sum()),comparable=len(a),primary_same=int(a.y.sum()))
        for k,t in [('hist','hist'),('week','wk_count'),('first','fst_count')]:
            vals[t]=sub.source.eq(k).sum()
            vals[k+'_events']=int(sub.loc[sub.source.eq(k),'y'].sum())
        for name,src,col in [('first','y_first','first_acute'),('min','y_min','min_acute'),('proxy','proxy_min','min_no_acute')]:
            vals[col]=int(a[src].sum())
            vals['lost_'+name]=sum(a.y.gt(a[src]))
            vals['added_'+name]=sum(a.y.lt(a[src]))
            assert vals['primary_same']-vals['lost_'+name]+vals['added_'+name]==vals[col]
        b.append(vals)
    for label,rows in [('urine',g),('baseline',b)]:
        df=pd.DataFrame(rows).set_index('pop')
        ref=pd.read_csv(W/f's9c_renal/renal_{label}.csv').set_index('pop')
        for c in ref.columns.intersection(df.columns):
            ok=df[c].notna()
            assert np.array_equal(df.loc[ok,c],ref.loc[ok,c]),c
        save(df.reset_index().convert_dtypes(),'renal_'+label)
if __name__=='__main__':
    env()
    q,v=select()
    outcomes(v)
    counts(renal(v),urine(v))
    print('Independent renal time courses, KRT and urine counts OK',len(v))
