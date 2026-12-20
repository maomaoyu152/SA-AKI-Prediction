"""Create only the aggregate inputs to figures 1–7. Run in the authorized workspace.
The public plotting interface in figures/render.py does not import this script.
"""
from pathlib import Path
import sys, json, subprocess
R=Path(__file__).resolve().parent
W=R.parent
T=R/'tables'
V=R/'test/orig_checks'
V.mkdir(parents=True,exist_ok=True)
T.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(W/'v35'))
from compact35 import c,d,y,tr,te,np,pd,ev,lgb,design
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
from scipy.special import logit,expit
from scipy.stats import rankdata
def read(prefix,name):
    return pd.read_csv(W/prefix/'tables'/f'{name}.csv')
def save(name,rows):
    t=pd.DataFrame(rows)
    assert len(t)>0 and not set(t.columns)&set('id subject_id hadm_id rid stay_id skin_id'.split())
    t.to_csv(T/f'fig_{name}.csv',index=False,encoding='utf-8-sig')
    return t
tests=[]
def chk(v,w,ref,dec=7):
    assert np.isclose(v,w,atol=1.e-9,rtol=1.e-10),(ref,v,w)
    tests.append([ref,v,round(w,dec),dec,1])
def counts():
    a=read('s9c/v33','funnel').query("branch=='S9c'").iloc[0]
    drops=read('v36','eligibility36').set_index('code').n
    seq='organ_timing after_esrd after_krt after_ref after_prior after_severe'.split()
    for k,(u,v) in enumerate(zip(seq[:-1],seq[1:]),1):chk(a[u]-a[v],drops[k],'drop'+str(k),0)
    chk(a.after_severe,drops.loc[6],'eligible_sessions',0)
    chk(a.clinical_first-a.unknown_n,len(y),'eligible_patients',0)
    chk(a.known_events,y.sum(),'records',0)
    for k,i in [('dev',tr),('late',te)]:
        chk(a[k],len(i),k+'_size',0);chk(a[k+'_events'],y[i].sum(),k+'_E',0)
    chk(a.uncertain,len(y)-len(tr)-len(te),'unassigned',0)
    chk(a.uncertain_e,y.sum()-y[tr].sum()-y[te].sum(),'unassigned_E',0)
    keep='paired organ_timing after_esrd after_krt after_ref after_prior after_severe clinical_first unknown_n known known_events uncertain uncertain_e n events dev dev_events late late_events'.split()
    save('flow',[{k:int(a[k]) for k in keep}])
    assert np.intersect1d(d.subject_id.iloc[tr],d.subject_id.iloc[te]).size==0
    assert d.subject_id.is_unique and d.hi.iloc[tr].max()<2017<=d.lo.iloc[te].min()
def figure_data():
    # Retain the apparent early fit separately from temporal performance.
    loc=W/'v35/private/candidates/M3direct'
    with np.load(loc/'main.npz') as z:
        assert np.array_equal(z['it'],tr) and np.array_equal(z['io'],te)
        pt=z['pred'];fit=z['train'];b=z['b'];fill=z['fill0']
    with np.load(c.path('main','Nine')) as z:
        assert np.array_equal(z['it'],tr) and np.array_equal(z['iv'],tr) and np.array_equal(z['io'],te)
        assert len(z['seeds'])==10 and int(z['chosen'])==9
        assert np.allclose(z['pred'],z['seedpred'].mean(0))
        cal=c.fitted(tr,z['oof'],'renal')
        fg=c.apply(cal,tr,z['fit']);pg=c.apply(cal,te,z['pred'])
    with np.load(W/'nt34/private/pred_late.npz') as z:
        assert np.max(np.abs(z['Nine_renal']-pg))<1e-9
        simple=z['Simple']
    assert np.max(np.abs(simple-c.simple(tr,te)[1]))<1e-9
    early={'Direct':fit,'GRU':fg};late={'Direct':pt,'GRU':pg,'Simple':simple}
    curves=[];metrics=[];bins=[];decisions=[];capacities=[]
    checks=read('v36','sensitivity36').query("panel=='late'").set_index('model')
    cb=read('v35','s6_late_bins');db=read('v35','s6_late_dca');cap=read('v35','s6_late_capacity')
    keys={'Direct':'M3direct','GRU':'Nine_renal','Simple':'Simple'}
    for model,p in late.items():
        for frac in [.05,.10,.20,.30,.40,.50]:
            q=int(np.ceil(frac*len(p)));cut=np.sort(p)[-q]
            s=(p>cut)+(p==cut)*((q-(p>cut).sum())/(p==cut).sum())
            n1=y[te]@s
            assert np.isclose(s.sum(),q)
            row=cap[(cap.tag==keys[model])&(cap.fraction==frac)]
            if len(row):chk(n1,row.tp.item(),f'{model}_cap{int(100*frac)}')
            capacities.append(dict(model=model,frac=frac,review=q,tp=n1,capture=n1/y[te].sum()))
    for label,bank,idx in [('fit',early,tr),('late',late,te)]:
        Y=y[idx].astype(int);n=len(Y);e=Y.sum();prev=Y.mean()
        for model in ['Direct','GRU']:
            meta=dict(sample=label,model=model)
            p=bank[model];assert len(p)==n and np.all((p>0)&(p<1))
            key=keys[model];ref=f'{label}_{model}'
            if model=='Direct':
                base=read('v35','s3_run_M3direct').query("job=='main'").iloc[0]
            else:base=read('nt34','metrics_late').query("tag=='Nine_renal'").iloc[0]
            auc=roc_auc_score(Y,p);ap=average_precision_score(Y,p)
            chk(auc,base['fit_auc' if label=='fit' else 'auc'],ref+'_auc')
            if label=='late':
                chk(ap,base.ap,ref+'_ap')
                chk(auc,checks.loc['Direct' if model=='Direct' else 'Nine','auc'],ref+'_v36auc')
            # Compute exact AP and AUROC independently with grouped ties.
            pos=np.argsort(-p,kind='stable');s=p[pos];a=Y[pos];last=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
            k=last+1;tp=a.cumsum()[last];fp=k-tp
            chk(np.sum((tp/k)*np.diff(np.r_[0,tp])/e),ap,ref+'_ap_replay')
            chk((rankdata(p)@Y-e*(e+1)/2)/(e*(n-e)),auc,ref+'_rank_auc')
            metrics.append(dict(**meta,n=n,events=e,rate=prev,auc=auc,ap=ap,brier=np.mean((Y-p)**2)))
            # Plot grouped ranks only. No score cutoffs or patient labels are released.
            cuts=np.searchsorted(k,np.arange(12,n-11,12))
            cuts=np.unique(np.r_[cuts,len(k)-1]);kept=[];last_n=0
            for t in cuts:
                if k[t]-last_n>=12 and n-k[t]>=12:
                    kept.append(t);last_n=k[t]
            kept.append(len(k)-1)
            assert np.diff(np.r_[0,k[kept]]).min()>=12
            for j in kept:
                curves.append(dict(**meta,rank_n=k[j],fpr=fp[j]/(n-e),recall=tp[j]/e,precision=tp[j]/k[j]))
            for lo,hi in [(0,.02),(.02,.05),(.05,.10),(.10,.15),(.15,.25),(.25,.4),(.4,1.)]:
                group=(p>=lo)&(p<hi)
                assert group.sum()>=12
                bs=dict(**meta,lo=lo,hi=hi,n=group.sum(),predicted=p[group].mean(),observed=Y[group].mean())
                if label=='late':
                    old=cb[(cb.tag==key)&(cb.lo==lo)].iloc[0]
                    assert int(old.mean_count)==group.sum()
                    for var in ['observed','predicted']:chk(bs[var],old[var],ref+'_'+var+str(int(lo*100)))
                bins.append(bs)
            for t in np.arange(1,31)/100:
                flag=p>=t
                tn,fp,fn,tp=confusion_matrix(Y,flag,labels=[0,1]).ravel()
                nb=(tp-fp*t/(1-t))/n
                assert np.isclose(np.mean(flag*(Y-t))/(1-t),nb)
                z0=dict(**meta,threshold=t,tp=tp,fp=fp,fn=fn,tn=tn,sens=tp/e,ppv=tp/(tp+fp),alerts100=100*(tp+fp)/n,
                        false100=100*fp/n,nne=(tp+fp)/tp,nb=nb,all_nb=(prev-t)/(1-t),oracle=prev)
                if label=='late':
                    old=db[(db.tag==key)&(db.threshold==t)].iloc[0]
                    for var in 'tp fp fn tn sens ppv all_nb'.split():assert np.isclose(z0[var],old[var])
                    chk(nb,old.nb,ref+'_nb'+str(round(t*100)))
                decisions.append(z0)
    save('capacity',capacities);save('roc_pr',curves);save('calibration',bins);save('policy',decisions)
    print(save('metrics',metrics).round(6).to_string(index=False))
    # Late TreeSHAP on the calibrated log-odds scale. Grouped beeswarm and risk-ordered paths.
    x0,feat,sel=design();names=sel['M3direct']+list(c.renal)
    X=np.c_[x0[:,[feat.index(t) for t in sel['M3direct']]],c.renal.to_numpy(float)]
    assert list(read('v36','variants36').query("variant=='Direct'").features.item().split())==names
    xx=np.where(np.isfinite(X[te]),X[te],fill)
    m=lgb.Booster(model_file=str(loc/'main.txt'));sh=m.predict(xx,pred_contrib=True,num_threads=1)
    phi=sh[:,:-1]*b[1];bias=sh[:,-1]*b[1]+b[0];score=logit(pt)
    assert np.ptp(bias)<1e-10 and np.max(abs(phi.sum(1)+bias-score))<1e-9
    importance=abs(phi).mean(0);rank=read('v36','explain36_rank').query("level=='feature'").set_index('name')
    assert np.isclose(importance,rank.loc[names,'late_abs_contribution'].values).all()
    ix=np.argsort(-importance)[:10]
    ranks=[];swarm=[]
    for i in ix:
        nm=names[i];v=phi[:,i];x=X[te,i]
        ranks.append(dict(name=nm,value=importance[i]))
        chk(importance[i],rank.at[nm,'late_abs_contribution'],'shap_'+nm)
        lo,hi=np.nanquantile(x,[.05,.95])
        norm=np.clip((x-lo)/(hi-lo),0,1)
        order=np.lexsort((x,v))
        for group in np.array_split(order,len(order)//12):
            u=norm[group];valid=np.isfinite(u)
            swarm.append(dict(name=nm,n=len(group),contribution=v[group].mean(),color=round(float(np.median(u[valid])),2) if valid.mean()>=.5 else -1.))
    save('swarm',swarm);print(save('rank',ranks).round(5).to_string(index=False))
    # Keep first nine named variables in the path, plus sum of the 42 others.
    ix=ix[:9];other=np.delete(phi,ix,axis=1).sum(1)
    parts=np.column_stack([other,phi[:,ix[::-1]]])
    path=np.column_stack([bias,bias[:,None]+parts.cumsum(1)])
    assert np.max(abs(path[:,-1]-score))<1e-9
    ordered=np.argsort(score,kind='stable')
    groups=np.array_split(ordered,100)
    rows=[]
    for j,g in enumerate(groups):
        rows.append(dict(order=j+1,n=len(g),**dict(zip(['base','other']+[names[i] for i in ix[::-1]],path[g].mean(0)))))
    save('paths',rows)
    ix2=ordered[-307:];wf=read('v36','explain36_waterfall');assert np.isclose(sum(wf.value[:-1]),wf.value.iloc[-1])
    for v in wf.itertuples():
        if v.name=='base':a=bias[ix2].mean()
        elif v.name=='total':a=score[ix2].mean()
        elif v.name=='other':a=phi[ix2][:,[i for i,t in enumerate(names) if t not in set(wf.name)]].sum(1).mean()
        else:a=phi[ix2,names.index(v.name)].mean()
        chk(a,v.value,'waterfall_'+v.name)
    save('waterfall',wf)
if __name__=='__main__':
    if '--qc-only' not in sys.argv:
        counts();figure_data()
        pd.DataFrame(tests,columns=['ref','raw','shown','places','scale']).to_csv(V/'numbers.csv',index=False)
    # A local evidence snapshot allows qc.py to bind only files in its own directory.
    import shutil
    evidence=[R/'orig_data.py']+sorted(T.glob('fig_*.csv'))
    for path in evidence:shutil.copyfile(path,V/path.name)
    expected=14+3*4+3*4+2*2+2*2*7+2*30+10+11
    spec=dict(run='V36_fig01to07',checks=[dict(profile='numbers',csv='numbers.csv',expected=expected)],evidence=[f.name for f in evidence])
    (V/'figqc.json').write_text(json.dumps(spec),encoding='utf8')
    subprocess.run([sys.executable,'-I',str(Path(__file__).resolve().parents[2]/'workflow/qc.py'),'check',str(V/'figqc.json')],check=True)
