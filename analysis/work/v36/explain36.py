"""M3direct exact calibrated-logit TreeSHAP, independent leaf expansion, and AUC contrast by ratios."""
from pathlib import Path
from itertools import combinations
import os,sys
R=Path(__file__).resolve().parent;Q=R.parent/'v35'
T=R/'tables';V=R/'private'
T.mkdir(exist_ok=True);V.mkdir(exist_ok=True)
sys.path.insert(0,str(Q))
from compact35 import design,c,lgb,jobs,np,pd,y,d,te
from scipy.special import logit,expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
os.chdir(R)
src=Q/'private/candidates';z=c.z
def save(x,n):
    t=pd.DataFrame(x)
    assert not set(t.columns)&set('hadm_id subject_id intime stay_id charttime rid'.split())
    t.to_csv(T/('explain36_'+n+'.csv'),index=False,encoding='utf-8-sig')
    return t
x0,feats,sub=design()
names=sub['M3direct']+list(c.renal)
x=np.c_[x0[:,[feats.index(t) for t in sub['M3direct']]],c.renal.to_numpy(float)]
lab=pd.read_csv(Q/'tables/s3_features.csv')
assert lab[lab.tag=='M3direct'].feature.tolist()==names==lab[lab.tag=='M3'].feature.tolist()
assert x.shape==(8640,51) and np.isfinite(x[:,names.index('logbase')]).all() and not np.isinf(x).any()
assert np.array_equal(~np.isfinite(x[:,names.index('logratio')]),z.no_pre.eq(1))
def group(f):
    if f in ['logbase','logratio','delta','stage','Last_l_SCr','Change_l_SCr']:return 'Cr_levels_and_change'
    if f in ['unseen','delta_missing','delay','freq','hist','first']:return 'Cr_history_and_availability'
    if f in names[:8]:return 'baseline'
    if '_v_' in f:return 'vital_signs'
    if f.endswith(('_WBC','_RBC','_PLT','_Hb','_RDW','_Hct','_PT','_PTT','_INR')):return 'blood_coagulation'
    if f.endswith(('_pH','_HCO3','_AG','_lactate','_pCO2')):return 'acid_base_lactate'
    return 'other_labs'
groups=np.array([group(f) for f in names]);renal=np.char.startswith(groups,'Cr_')
def paths(m,A,ref):
    residual=np.zeros_like(ref);pairs={};splits=[]
    def walk(node,conditions):
        if 'leaf_index' in node:
            # Expand each leaf product in indicators of feature availability to the explainer.
            keys=list(conditions);assert len(keys)<=2
            for k in range(len(keys)+1):
                for cols in combinations(keys,k):
                    value=node['leaf_value']
                    for col,(frac,match) in conditions.items():value=value*((match-frac) if col in cols else frac)
                    if not k:residual[:,-1]+=value
                    if k==2:
                        a,b=sorted(cols);pairs.setdefault((a,b),np.zeros(len(A)))[:]+=value
                    for col in cols:residual[:,col]+=value/k
            return
        s=node['split_feature'];t=node['threshold'];assert node['decision_type']=='<='
        mask=A[:,s]<=t
        splits.append((s,t,node['split_gain']))
        for way,hit in [('left_child',mask),('right_child',~mask)]:
            child=node[way];count=child.get('internal_count',child.get('leaf_count'))
            old=conditions.get(s,(1.,True))
            state=conditions.copy();state[s]=(old[0]*count/node['internal_count'],old[1]&hit)
            walk(child,state)
    for tree in m.dump_model()['tree_info']:walk(tree['tree_structure'],{})
    err=abs(residual-ref).max();assert err<1e-9
    return pairs,splits,err
def patient_groups(j):
    v=z.ratio.to_numpy()[j];u=z['last'].to_numpy()[j];b=z.base.to_numpy()[j]
    return np.select([np.isnan(v),v<1-1e-8,abs(v-1)<1e-8,u+1e-8<1.5*b,u+1e-8<2*b],['unseen','below1','equal1','1to1.5','1.5to2'],'atLeast2')
def contrast(j,pp,prev,key,k):
    """Decompose AUC difference by ordered event and nonevent pairs, handling ties at 0.5."""
    label=y[j];evt=label==1;non=~evt;den=evt.sum()*non.sum()
    a=patient_groups(j)
    cat=np.unique(a);delta=0.;total=0
    for g in cat:
        f=(a==g)&evt
        if f.sum()==0:continue
        for h in cat:
            b=(a==h)&non
            if b.sum()==0:continue
            def score(v):
                u=np.sort(v[b]);return .5*(np.searchsorted(u,v[f],'left').sum()+np.searchsorted(u,v[f],'right').sum())
            raw=score(pp)-score(prev);nn=f.sum()*b.sum()
            total+=nn;delta+=raw/den
            comp.append(dict(fold=key,comparator=k,positive_group=g,negative_group=h,pair_weight=nn/den,change=raw/den))
    assert den==total and abs(delta-(roc_auc_score(label,pp)-roc_auc_score(label,prev)))<1e-12
    return delta
def replay(key,i,j):
    loc=src/'M3direct'
    with np.load(loc/f'{key}.npz') as h:
        assert all(np.array_equal(h[k],v) for k,v in [('it',i),('io',j)])
        a,b=h['b'];assert b>0
        fill=h['fill0'];pp=h['pred'];raw=h['raw'];oof=h['oof']
        assert (np.nanmedian(x[i],axis=0)==fill).all()
    xx=np.where(np.isfinite(x[j]),x[j],fill)
    m=lgb.Booster(model_file=str(loc/f'{key}.txt'))
    phi=m.predict(xx,pred_contrib=True,num_threads=1)
    assert len(phi)==len(j) and phi.shape[1]==52
    pairs,splits,e0=paths(m,xx,phi)
    iraw=abs(phi.sum(1)-logit(raw)).max()
    U=phi[:,:-1]*b;bias=phi[:,-1]*b+a
    err=abs(expit(U.sum(1)+bias)-pp).max()
    assert err<1e-10 and iraw<1e-9 and np.ptp(bias)<1e-10
    dev_res=expit(a+b*logit(oof))-y[i];eq=max(abs(dev_res.sum()),abs(dev_res@logit(oof)));assert eq<1e-6
    with np.load(src/'M3'/f'{key}.npz') as hh:
        assert np.array_equal(hh['io'],j) and np.array_equal(hh['it'],i)
        prev=hh['pred']
    aucgap=contrast(j,pp,prev,key,'M3')
    gain=m.feature_importance('gain');counts=m.feature_importance('split')
    groups_unique=list(dict.fromkeys(groups))
    gg=np.stack([U[:,groups==f].sum(1) for f in groups_unique],axis=1)
    assert np.allclose(gg.sum(1),U.sum(1),atol=1e-12,rtol=0)
    for lev,mat,items in [('feature',U,names),('group',gg,groups_unique)]:
        strength=abs(mat).mean(0)
        rank=rankdata(-strength,method='average')
        for idx,f in enumerate(items):
            cols=np.arange(len(names))==idx if lev=='feature' else groups==f
            rs.append(dict(fold=key,level=lev,name=f,abs_contribution=strength[idx],signed_contribution=mat[:,idx].mean(),rank=rank[idx],top10=int(rank[idx]<=10 and strength[idx]>0),used=int(counts[cols].sum()>0),splits=counts[cols].sum(),gain_share=gain[cols].sum()/gain.sum()))
    for (u,v),values in pairs.items():
        inter.append(dict(fold=key,feature1=names[u],feature2=names[v],abs_interaction=abs(values*b).mean(),mean_interaction=(values*b).mean()))
    for idx,f in enumerate(names):
        if counts[idx]==0:continue
        cut=np.unique([t for s,t,g in splits if s==idx]);assert len(cut)>0 and len(cut)<=counts[idx]
        msk=np.isnan(x[j,idx]);atfill=x[j,idx]==fill[idx]
        active.append(dict(fold=key,feature=f,split_count=counts[idx],cutpoints=len(cut),min_cut=cut.min(),max_cut=cut.max(),training_fill=fill[idx],below_fill=(cut<fill[idx]).sum(),above_fill=(cut>=fill[idx]).sum(),n_missing=msk.sum(),n_observed_at_fill=atfill.sum(),signed_if_missing=U[msk,idx].mean() if msk.any() else np.nan,signed_if_observed=U[~msk,idx].mean()))
    checks.append(dict(fold=key,n_fit=len(i),n_eval=len(j),nonzero_splits=(counts>0).sum(),n_splits=counts.sum(),n_unique_pairs=len(pairs),alpha=a,beta=b,mae_path_max=e0,raw_error=iraw,cal_score=eq,p_final_error=err,renal_fraction=abs(U[:,renal]).sum()/abs(U).sum(),auc_change=aucgap))
    return U,bias,pp,prev
checks=[];inter=[];rs=[];active=[];comp=[]
U=np.zeros_like(x);B=np.zeros(len(y));L=B.copy();P=L.copy();M=L.copy()
seen=np.zeros((3,len(y)),int)
for k,i,j in jobs:
    if not (k.startswith('u') or k=='main'):continue
    p,b,pr,mp=replay(k,i,j)
    if k=='main':Late,LL,PT,MT=p,b,pr,mp
    else:
        seen[int(k[1]),j]+=1
        U[j]+=p/3;B[j]+=b/3;L[j]+=logit(pr)/3;P[j]+=pr/3;M[j]+=mp/3
assert (seen==1).all() and abs(L-B-U.sum(1)).max()<1e-9
cl=save(checks,'checks');assert len(cl)==16
print(cl[['fold','nonzero_splits','renal_fraction','auc_change']].round(4).to_string(index=False))
print(cl[['mae_path_max','raw_error','cal_score','p_final_error']].max())
rk=save(rs,'folds');save(active,'splits')
assert len(rk[rk.level=='feature'])==16*51
a=rk[rk.fold!='main'].groupby(['level','name']).agg(cv_abs=('abs_contribution','mean'),rank_min=('rank','min'),rank_max=('rank','max'),top10_folds=('top10','sum'),used_folds=('used','sum'),mean_splits=('splits','mean'),cv_gain=('gain_share','mean'))
tt=rk[rk.fold=='main'].set_index(['level','name'])[['abs_contribution','rank','splits','gain_share']].add_prefix('late_')
rank=save(a.join(tt).reset_index().sort_values(['level','cv_abs'],ascending=[True,False]),'rank')
print(rank[rank.level=='feature'].head(15).round(4).to_string(index=False))
print(rank[rank.level=='group'].round(4).to_string(index=False))
pairs=pd.DataFrame(inter)
pivot=pairs.pivot(index=['feature1','feature2'],columns='fold',values='abs_interaction').fillna(0)
mean=pivot.drop(columns='main')
pair=save(pd.DataFrame(dict(cv_abs=mean.mean(1),cv_used=(mean>0).sum(1),late_abs=pivot.main)).reset_index().sort_values('cv_abs',ascending=False),'pairs')
print(pair.head(8).round(5).to_string(index=False))
r=pd.DataFrame(comp)
cv=r.query("fold!='main'").groupby(['positive_group','negative_group'])[['pair_weight','change']].sum()/15
late_c=r.query("fold=='main'").set_index(['positive_group','negative_group'])[['pair_weight','change']]
cc=save(cv.add_prefix('cv_').join(late_c.add_prefix('late_'),how='outer').fillna(0).reset_index(),'auc_cells')
assert abs(cc.cv_change.sum()-cl.query("fold!='main'").auc_change.mean())<1e-9 and abs(cc.late_change.sum()-cl.query("fold=='main'").auc_change.item())<1e-9
print(cc.groupby('positive_group')[['cv_change','late_change']].sum().round(6).to_string())
print(cc.groupby('negative_group')[['cv_change','late_change']].sum().round(6).to_string())
rr=[];dep=[]
vis=np.column_stack([x[:,i] if k not in ('logbase','logratio','delta','delay','freq') else z[dict(logbase='base',logratio='ratio',delta='change',delay='lag',freq='n48')[k]] for i,k in enumerate(names)])
for label,ix,pr,pr0,vals in [('cv',np.arange(len(y)),P,M,U),('time',te,PT,MT,Late)]:
    groups=patient_groups(ix)
    for g in np.unique(groups):
        sel=groups==g;parts=ix[sel]
        rr.append(dict(panel=label,group=g,n=sel.sum(),events=y[parts].sum(),observed=y[parts].mean(),predicted_direct=pr[sel].mean(),predicted_M3=pr0[sel].mean(),renal_contribution=vals[sel][:,renal].sum(1).mean(),logratio_contribution=vals[sel,names.index('logratio')].mean()))
    for nm in ['logbase','logratio','Last_l_SCr','delta','Last_l_AG','Last_l_lactate','Last_l_pH','age']:
        ni=names.index(nm);raw=vis[ix,ni]
        cuts=np.unique(np.nanquantile(raw,np.arange(.1,1,.1)))
        strata=np.where(np.isfinite(raw),np.searchsorted(cuts,raw)+1,0)
        for b in np.unique(strata):
            idx=strata==b
            if idx.sum()<15:continue
            dep.append(dict(panel=label,feature=nm,decile=b,n=idx.sum(),median=np.median(raw[idx]) if b else np.nan,mean=vals[idx,ni].mean(),q25=np.quantile(vals[idx,ni],.25),q75=np.quantile(vals[idx,ni],.75)))
print(save(rr,'ratio_groups').round(5).to_string(index=False))
save(dep,'dependence')
sel=np.argsort(-PT,kind='stable')[:307]
assert PT[sel].min()>np.sort(PT)[-308]
v=Late[sel].mean(0);best=np.argsort(-abs(v))[:8]
wf=[dict(step='base',name='base',value=LL[sel].mean())]
wf.extend(dict(step='feature',name=names[k],value=v[k]) for k in best)
wf.extend([dict(step='feature',name='other',value=v.sum()-v[best].sum()),dict(step='end',name='total',value=logit(PT[sel]).mean())])
assert abs(sum(t['value'] for t in wf[:-1])-wf[-1]['value'])<1e-10
print(save(wf,'waterfall').to_string(index=False))
np.savez(V/'explain36_plot.npz',x=vis,contrib=U,names=names)
