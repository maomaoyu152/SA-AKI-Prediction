"""Cross-check saved files, network transforms and conditional calibration in controlled environment."""
from netplus import *
from scipy.special import logit
from scipy.stats import rankdata
from scipy.optimize import root
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
import json
def distinct(a,b):
 assert not np.intersect1d(co.subject_id.iloc[a],co.subject_id.iloc[b]).size
def audit_pack(i,path):
 with np.load(path) as h:
  a=x[i].reshape(-1,29).astype('d')
  s=sta[i].astype('d')
  med=np.nanmedian(s,axis=0);s=np.where(np.isfinite(s),s,med)
  values=dict(fill=med,sm=s.mean(0),sd=s.std(0),center=np.nanmedian(a,0),scale=np.nanstd(a,0))
  for k,v in values.items():
   if k in ('sd','scale'):v[v<1.e-6]=1.
   np.testing.assert_allclose(v,h[k],rtol=0.00015,atol=0.0001,err_msg='independent scaling '+k)
  elapsed=np.zeros_like(x)
  for hour in range(6):
   elapsed[:,hour]=(hour+1-np.max(np.where(cnt[:,:hour]>0,np.arange(1,hour+1)[None,:,None],0),axis=1,initial=0))/6.
  static=(np.where(np.isnan(sta),h['fill'],sta)-h['sm'])/h['sd']
  data=np.concatenate([np.nan_to_num((x-h['center'])/h['scale']), (cnt>0).astype('f'),elapsed,np.log1p(cnt)],axis=-1)
 pack,_=transform(i)
 assert np.array_equal(pack[0].numpy(),data) and np.array_equal(pack[1].numpy(),static)
 return pack
def renal_check(i,j,p,oof,b):
 z=c.renal.to_numpy('d')
 z=np.where(np.isfinite(z),z,np.nanmedian(z[i],axis=0))
 scale=z[i].std(0);scale[[0,1,5,8,9]]=1.;scale[scale<1e-8]=1.
 z=(z-z[i].mean(0))/scale
 X=np.c_[np.ones(len(i)),logit(oof),z[i]]
 target=np.r_[0.,1.,np.zeros(10)]
 def equations(coef):
  return X.T@(expit(X@coef)-y[i])+np.r_[0.,1.,np.full(10,4.)]*(coef-target)
 fit=root(equations,target,tol=1e-11)
 assert max(abs(equations(fit.x)))<2e-6 and max(abs(fit.x-b))<1.e-6
 return expit(np.c_[np.ones(len(j)),logit(p),z[j]]@fit.x)
def auc(label,p):
 n=label.sum();return ((label@rankdata(p))-n*(n+1)/2)/(n*(len(p)-n))
def main():
 splitrows=[];summary=[];seeds=[];coverage=[];curves=[];nums=[]
 def num(k,raw,shown):
  assert abs(raw-shown)<1e-8
  nums.append([k,float(raw),round(float(shown),7),7,1])
 def splits(k,a,b):
  distinct(a,b)
  splitrows.extend((k,str(idx+1),label) for label,sel in [('train',a),('test',b)] for idx in sel)
 expected={'main':(4922,3069),'H':(4591,2858),'H0':(4390,2652),'V0':(3912,2410),'CP':(3937,4054)}
 with np.load(W/'v36/private/flags.npz') as fl:
  high=fl['high_now'];unknown=fl['unknown']
 one=co.knownstage.eq(1).to_numpy()
 for tag,(ni,nj) in expected.items():
  main=tag=='main'
  folder=E/'main_Nine' if main else V/('netplus_'+tag)
  file=E/'main_Nine.npz' if main else V/f'netplus_{tag}.npz'
  with np.load(file) as data:
   i,j=data['it'],data['io']
   if tag=='CP':
    assert np.array_equal(j[-3069:],te) and np.array_equal(np.sort(np.r_[i,j[:-3069]]),tr)
    ix,jx=indices(tag);assert np.array_equal(i,ix) and np.array_equal(j,jx)
   else:
    use={'main':np.ones(len(y),bool),'H':~high,'H0':~(high|one),'V0':~(high|one|unknown)}[tag]
    assert np.array_equal(i,np.flatnonzero((co.hi<2017)&use&(co.lo<=co.hi))) and np.array_equal(j,np.flatnonzero((co.lo>=2017)&use&(co.lo<=co.hi)))
   assert len(i)==ni and len(j)==nj and list(data['seeds'])==list(range(3101,3111))
   splits(tag,i,j)
   labels=np.full(len(y),np.nan);labels[i]=y[i]
   oof=np.full(len(d),np.nan)
   for f,(a,b) in enumerate(StratifiedKFold(n_splits=3,random_state=7810,shuffle=True).split(np.arange(len(i)),labels[i])):
    a=i[a];b=i[b]
    splits(f'{tag}_fold{f}',a,b)
    distinct(j,np.r_[a,b]);assert np.isnan(oof[b]).all()
    if main:
     pack,_=transform(a);tmp=[]
     _,oof[b]=fit(pack,a,b,3101,labels,curve=tmp)
     for r in tmp:curves.append(dict(fold=f,n_train=len(a),n_valid=len(b),**r))
    else:
     path=folder/f'inner_scale_{f}.npz'
     with np.load(path) as h:assert np.array_equal(h['it'],a) and np.array_equal(h['io'],b)
     pack=audit_pack(a,path)
     oof[b]=predict(load(pack,folder/f'inner_{f}.npz'),pack,b)
   internal_error=max(abs(data['oof']-oof[i]));assert internal_error<1e-8 and np.isnan(oof[j]).all()
   pack=audit_pack(i,folder/('scale_3101.npz' if main else 'scale.npz'))
   fitseeds=[];evalseeds=[]
   for n,seed in enumerate(data['seeds']):
    net=load(pack,folder/(f'{seed}_9.npz' if main else f'{seed}.npz'))
    fitseeds.append(predict(net,pack,i));evalseeds.append(predict(net,pack,j))
    assert np.array_equal(evalseeds[-1],data['seedpred'][n])
   raw=np.mean(evalseeds,0)
   assert np.array_equal(raw,data['pred'] if main else data['raw'])
   if main:
    with np.load(W/'nt34/private/map_Nine_renal.npz') as z:b=z['b']
    with np.load(W/'nt34/private/pred_late.npz') as z:p=z['Nine_renal']
   else:
    b=data['b'];p=data['pred']
   fitp=renal_check(i,i,np.mean(fitseeds,0),oof[i],b)
   verify=renal_check(i,j,raw,oof[i],b)
   error=max(abs(p-verify));assert error<1e-7
   if not main:assert max(abs(fitp-data['fit']))<1.e-7
   cal=c.fitted(i,oof[i],'renal')
   assert np.allclose(c.apply(cal,j,raw),p,atol=1.e-10,rtol=1.e-10)
   # The holdout for calibration is deliberately not scored here.
   ix=np.flatnonzero(np.isin(j,te));qq=p[ix];yy=y[j[ix]]
   q=c.ev.stats(yy,qq)
   num(tag+'_auc',auc(yy,qq),q['auc'])
   num(tag+'_brier',np.mean((verify[ix]-yy)**2),q['brier'])
   num(tag+'_oe',sum(yy)/sum(verify[ix]),q['oe'])
   num(tag+'_ap',average_precision_score(yy,verify[ix]),q['ap'])
   if main:
    prior=pd.read_csv(W/'v36/tables/sensitivity36.csv').query("panel=='late' and model=='Nine'").iloc[0]
    for fld in ['auc','ap','oe','brier','slope','cap20']:num('archive_'+fld,prior[fld],q[fld])
    for k,i0,j0 in [r for r in c.jobs if r[0].startswith('u')]:
     with np.load(c.path(k,'Nine')) as h,np.load(W/'nt34/private/oof_full.npz') as w:
      assert np.array_equal(i0,h['it']) and np.array_equal(j0,h['io'])
      pr=c.apply(c.fitted(i0,h['oof'],'renal'),j0,h['pred'])
      assert abs(pr-w['Nine_renal'][int(k[1]),j0]).max()<1.e-10
   summary.append(dict(model=tag,n_train=len(i),train_events=sum(y[i]),fit_auc=auc(y[i],fitp),n_parameters=sum(a.numel() for a in net.parameters()),inner_error=internal_error,eval_error=error,**q))
   for seed,pr in zip(data['seeds'],evalseeds):
    pr=c.apply(cal,j,pr)[ix]
    seeds.append(dict(model=tag,seed=seed,auc=auc(yy,pr),ap=average_precision_score(yy,pr),brier=np.mean((yy-pr)**2)))
   print(tag,len(i),len(ix),q['auc'],internal_error,error,flush=True)
 for panel,idx in [('full',np.arange(len(y))),('dev',tr),('late',te)]:
  obs=np.isfinite(x[idx]);rep=obs.sum(1)
  for f,name in enumerate(names):
   for h in range(6):
    v=obs[:,h,f]
    assert v.sum()==(cnt[idx,h,f]>0).sum()
    coverage.append(dict(panel=panel,feature=name,hour=h+1,n=len(idx),observed=int(v.sum()),rate=v.mean(),repeat2=int((rep[:,f]>=2).sum())))
 assert len(curves)==27 and len(seeds)==50 and len(coverage)==522
 summary=table(summary,'verify');table(seeds,'seeds');table(curves,'curve');table(coverage,'coverage')
 pd.DataFrame(splitrows,columns=['fold','subject','part']).to_csv(V/'netplus_splits.csv',index=False)
 pd.DataFrame(nums,columns=['ref','raw','shown','places','scale']).to_csv(V/'netplus_num.csv',index=False)
 checks=[dict(profile='split',csv='private/netplus_splits.csv',expected=sum(4*a+b for a,b in expected.values())),dict(profile='numbers',csv='private/netplus_num.csv',expected=26)]
 evidence=['netplus.py','netplus_verify.py','plan.md','gate.py']+['tables/netplus_'+name+'.csv' for name in ('verify','curve','coverage','seeds')]+[f'private/netplus_{tag}.npz' for tag in TARGETS]
 spec=R/'netplus.json';spec.parent.mkdir(exist_ok=True)
 spec.write_text(json.dumps(dict(run='V36GRU',checks=checks,evidence=evidence)),encoding='utf8')
 subprocess.run([sys.executable,'-I',str(Path(__file__).resolve().parents[2]/'workflow/qc.py'),'check',str(spec)],check=True)
if __name__=='__main__':main()
