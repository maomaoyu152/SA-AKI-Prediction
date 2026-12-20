from model36 import *
from estimate35 import calc
from scipy.stats import rankdata
def loadfit(k,t):
 name='netplus_'+k if t=='GRU' else k+'_'+t
 with np.load(P/(name+'.npz')) as a:return {v:a[v] for v in ['it','io','fit','pred'] if v in a}
def grumain():
 with np.load(c.path('main','Nine')) as h:
  assert np.array_equal(h['it'],tr) and np.array_equal(h['io'],te)
  b=c.fitted(tr,h['oof'],'renal')
  ff=c.apply(b,tr,h['fit']);pred=c.apply(b,te,h['pred'])
 with np.load(W/'nt34/private/pred_late.npz') as v:
  assert abs(pred-v['Nine_renal']).max()<1e-10
 return pred,ff
def bank(k):
 i,j=next((a,b) for name,a,b in sections() if name==k)
 ar={};fits={}
 for n in ['Direct','GRU','Ridge','RCS']:
  if k=='main' and n=='GRU':ar[n],fits[n]=grumain();continue
  h=orig(k) if k=='main' and n=='Direct' else loadfit(k,n)
  assert np.array_equal(i,h['it']) and np.array_equal(j,h['io'])
  ar[n]=h['pred'];fits[n]=h['train'] if 'train' in h else h['fit']
 if k=='main':
  for n in ['Backup','Offset']:ar[n]=loadfit(k,n)['pred']
  with np.load(W/'nt34/private/pred_late.npz') as b:
   for n,key in [('Simple','Simple'),('Dynamic','Dyn_renal'),('Static','Stat_renal'),('Standard','Standard_renal'),('Perm','Perm_renal')]:ar[n]=b[key]
  ar['LinearExt']=hold('M3','main')
 return i,j,ar,fits
def cap(yy,p):
 size=int(np.ceil(len(yy)*.2));v=np.sort(p)[-size];m=p>v
 return (yy[m].sum()+(size-sum(m))*yy[p==v].mean())/sum(yy)
def ci(g,m,tag,val):
 a,b=np.quantile(val[1:],[.025,.975])
 ints.append(dict(group=g,model=m,metric=tag,value=val[0],lo=a,hi=b,reps=2000))
def evaluate(g,idx,pr,i=None,ffs=None,pairs=None,boot=True):
 yy=y[idx];n=len(yy)
 for t,p in pr.items():
  assert len(p)==n and np.isfinite(p).all()
  fit=auc(y[i],ffs[t]) if ffs and t in ffs else np.nan
  if len(yy)<100 or min(yy.sum(),n-yy.sum())<20:
   s=dict(n=n,events=sum(yy),auc=auc(yy,p),ap=ap(yy,p),observed=yy.mean(),predicted=p.mean(),oe=sum(yy)/sum(p),brier=np.mean((yy-p)**2))
  else:s=ev.stats(yy,p)
  rows.append(dict(group=g,model=t,train_auc=fit,gap=fit-s['auc'],**s))
  for th in [.05,.1,.15]:
   f=p>=th;tp=sum(f*yy);fp=f.sum()-tp;fn=sum(yy)-tp;tn=n-tp-fp-fn
   rat=lambda a,b:a/b if b else np.nan
   sens=tp/sum(yy);spec=tn/(n-sum(yy));ppv=rat(tp,f.sum());npv=rat(tn,tn+fn)
   util.append(dict(group=g,model=t,threshold=th,n=n,events=yy.sum(),review=f.sum(),tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=sens,specificity=spec,ppv=ppv,npv=npv,nne=rat(f.sum(),tp),accuracy=(tp+tn)/n,balanced=(sens+spec)/2,LRpos=rat(sens,1-spec),LRneg=rat(1-sens,spec),F1=2*tp/(2*tp+fp+fn),MCC=rat(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),NB=(tp-fp*th/(1-th))/n))
 if not boot:return
 rng=np.random.default_rng(36);pieces={}
 for st in range(0,2000,100):
  w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(100)],dtype=np.int16)
  if st==0:w=np.vstack((np.ones(n,dtype=np.int16),w))
  for t,p in pr.items():
   z=calc(w,yy,p,g=='main' and t in ['Direct','GRU','RCS','Ridge'])
   for th in [.05,.1,.15]:
    flag=(p>=th).astype(float)
    z['nb%02d'%(th*100)]=w@(flag*(yy-th)/(1-th))/n
    if g=='main':
     z['se%02d'%(th*100)]=(w@(flag*yy))/(w@yy)
     z['ppv%02d'%(th*100)]=(w@(flag*yy))/np.maximum(w@flag,1)
   ix=np.argsort(-p);bd=np.r_[np.where(np.diff(p[ix])!=0)[0],len(p)-1]
   tot=w[:,ix].cumsum(1)[:,bd];pos=(w[:,ix]*yy[ix]).cumsum(1)[:,bd];r=np.arange(len(w));h=(tot>=np.ceil(.20*n)).argmax(1)
   before=np.where(h,tot[r,h-1],0);btp=np.where(h,pos[r,h-1],0)
   z['capture20']=(btp+(np.ceil(.2*n)-before)*(pos[r,h]-btp)/(tot[r,h]-before))/pos[:,-1]
   for m,v in z.items():pieces.setdefault((t,m),[]).append(v)
 results={k:np.concatenate(v) for k,v in pieces.items()}
 for (t,m),v in results.items():
  assert np.isfinite(v).all()
  ci(g,t,m,v)
  for l,b in (pairs or []):
   if t==l and (b,m) in results:ci(g,l+'-'+b,m,v-results[b,m])
def conformal():
 i,j,pr,_=bank('CP')
 assert not set(i)&set(j) and not set(cb)&set(te)
 cp=[];sizes=[];ch=[]
 for m,p in pr.items():
  z=p[:len(cb)];x=p[len(cb):];yy=y[te].astype(int)
  for rate in np.arange(75,96,2.5):
   cut=[]
   for c0 in [0,1]:
    r=z[y[cb]==c0];v=np.sort(r if c0==0 else 1-r)
    h=int(np.ceil((len(v)+1)*rate/100))
    cut.append(v[h-1] if h<=len(v) else 1.)
   a=x<=cut[0];b=1-x<=cut[1]
   hit=np.where(yy,b,a);u=a^b
   cp.append(dict(model=m,nominal=rate/100,ntrain=len(i),ncal=len(cb),cal_events=int(y[cb].sum()),n=len(x),events=yy.sum(),q0=cut[0],q1=cut[1],overall=hit.mean(),negative=hit[yy==0].mean(),positive=hit[yy==1].mean(),single=u.mean(),double=(a&b).mean(),empty=(~(a|b)).mean(),single_accuracy=hit[u].mean() if u.any() else np.nan))
   for name,f in [('negative',a&~b),('double',a&b),('positive',b&~a),('empty',~(a|b))]:
    sizes.append(dict(model=m,nominal=rate/100,category=name,n=f.sum(),events=yy[f].sum(),share=f.mean(),risk=yy[f].mean() if f.any() else np.nan))
    if rate==90 and f.any():
     s=co.iloc[te[f]]
     ch.append(dict(model=m,category=name,n=len(s),age=s.age.median(),ckd=s.ckd.mean(),death=s.hosp_death.mean(),visible1=c.z.visible1.iloc[te[f]].mean(),unseen=c.z.no_pre.iloc[te[f]].mean()))
 save(cp,'conformal');save(sizes,'set_sizes');save(ch,'set_profiles')
def runall():
 global rows,ints,util
 rows=[];ints=[];util=[]
 i,j,a,f=bank('main')
 evaluate('main',j,a,i,f,[('Direct',t) for t in a if t!='Direct']+[('GRU',b) for b in ['Standard','Perm','Dynamic','RCS']]+[('RCS','Ridge'),('Backup','Direct'),('Offset','Direct')])
 for k,m in masks().items():
  i,j,r,ff=bank(k);assert np.array_equal(te[m[te]],j)
  for t in ['Direct','GRU']:r['locked'+t]=a[t][m[te]]
  evaluate(k,j,r,i,ff,[('Direct','GRU'),('Direct','RCS'),('Direct','Ridge'),('Direct','lockedDirect'),('GRU','lockedGRU')])
  if k=='H':
   for nm,v in [('stage1',c.z.visible1.eq(1)),('unknown',c.z.no_pre.eq(1)),('visible0',(c.z.visible1.eq(0)&c.z.no_pre.eq(0)))]:
    use=v.to_numpy()[j];evaluate('H_'+nm,j[use],{t:p[use] for t,p in r.items()},boot=False)
  print(k,flush=True)
 for key,g in [('unseen',c.z.no_pre.eq(1)),('visible',c.z.no_pre.eq(0)),('pending',c.z.no_pre.eq(1)&co.pre_n.fillna(0).gt(0)),('nosample',c.z.no_pre.eq(1)&co.pre_n.fillna(0).eq(0))]:
  use=g.values[te]
  evaluate(key,te[use],{t:a[t][use] for t in ['Direct','Backup','Offset','GRU','RCS']},pairs=[('Backup','Direct'),('Offset','Direct')],boot=key in ['unseen','visible'])
 conformal()
 df=save(rows,'performance');save(util,'utility');save(ints,'intervals')
 print(df[df.group.isin(['main','unseen','V0'])][['group','model','n','events','auc','ap','brier','oe']].round(4).to_string(index=False))
if __name__=='__main__':runall()
