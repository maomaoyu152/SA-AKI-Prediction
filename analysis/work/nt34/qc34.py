from clinical34 import *
import subprocess
from scipy.special import logit
def auc(yy,p):
 n=yy.sum();return ((rankdata(p)*yy).sum()-.5*n*(n+1))/n/(len(yy)-n)
def run():
 checks=[];sc=[]
 def eq(k,x,t,dec=6):
  assert abs(x-t)<1e-8,(k,x,t)
  checks.append((k,float(x),round(float(t),dec),dec,1))
 for panel,prefix,sample in [('dev','r',tr),('full','u',allidx)]:
  T=pd.read_csv(S/f'metrics_{panel}.csv').set_index(['job','tag'])
  C=pd.read_csv(S/f'cv_{panel}.csv').set_index('tag')
  oof=np.load(P/f'oof_{panel}.npz')
  assert len(T)==15*41 and T.index.is_unique
  count=np.zeros((3,len(d)),int)
  for k,i,j in jobs:
   if k[0]!=prefix:continue
   assert not np.intersect1d(d.subject_id.iloc[i],d.subject_id.iloc[j]).size
   assert np.array_equal(np.sort(np.r_[i,j]),sample)
   sc.extend([(k,int(a)+1,'train') for a in i]+[(k,int(a)+1,'test') for a in j])
   rr=int(k[1]);count[rr,j]+=1;idx=np.searchsorted(sample,j)
   for tag in oof.files:
    pp=oof[tag][rr,idx];row=T.loc[(k,tag)]
    eq(k+'_'+tag+'_auc',auc(y[j],pp),row.auc)
    eq(k+'_'+tag+'_br',np.dot(y[j]-pp,y[j]-pp)/len(pp),row.brier)
   for name in models:
    with np.load(path(k,name)) as f:
     assert all(np.array_equal(f[a],b) for a,b in [('it',i),('iv',i),('io',j)])
     if name in ['Nine','Standard','Perm']:assert int(f['chosen'])==9
     if name=='Long':assert int(f['chosen'])==f['grid'][1+np.argmin(f['losses'][1:])]
     eq(k+name+'fit',auc(y[i],f['fit']),T.at[(k,name+'_raw'),'fit_auc'])
  assert (count[:,sample]==1).all() and count.sum()==len(sample)*3
  for tag in C.index:
   rows=T.xs(tag,level=1)
   eq(panel+tag+'gap',(rows.fit_auc-rows.auc).mean(),C.at[tag,'gap'])
   eq(panel+tag+'mean',rows.auc.mean(),C.at[tag,'auc'])
 assert d.hi.values[tr].max()<2017<=d.lo.values[te].min()
 sc.extend([('main',int(a)+1,'train') for a in tr]+[('main',int(a)+1,'test') for a in te])
 aa=late_preds();r=pd.concat([pd.read_csv(S/'metrics_late.csv'),pd.read_csv(S/'matched12_late.csv')]).set_index('tag')
 assert len(r)==51 and set(r.index)==set(aa)
 ci=pd.read_csv(S/'late_intervals.csv')
 dec=pd.read_csv(S/'late_deciles.csv');rev=pd.read_csv(S/'review_capacity.csv')
 for tag,q in aa.items():
  yy=y[te];row=r.loc[tag]
  eq(tag+'late',auc(yy,q),row.auc)
  eq(tag+'ap',np.sum(yy[np.argsort(-q)]*(np.cumsum(yy[np.argsort(-q)])/np.arange(1,len(q)+1)))/yy.sum(),row.ap) if len(np.unique(q))==len(q) else None
  eq(tag+'brier',((yy-q)**2).mean(),row.brier)
  eq(tag+'oe',yy.mean()/q.mean(),row.oe)
  a=dec[dec.tag==tag]
  eq(tag+'deciles',np.average(a.predicted,weights=a.n),q.mean())
  assert a.events.sum()==273 and a.n.sum()==3069
  if tag!='Simple':
   name,method=tag.split('_',1)
   with np.load(P/f'map_{tag}.npz') as trf:
    b=trf['b'];l=b[0]+b[1]*logit(aa[name+'_raw'])
    if len(b)>2:
     x=renal.to_numpy()[te,:len(b)-2]
     x=np.where(np.isfinite(x),x,trf['fill'])
     l+=((x-trf['mean'])/trf['scale'])@b[2:]
    assert np.max(abs(q-expit(l)))<1.e-8
  if tag in tags:
   for m in ['auc','ap','brier','oe','cap20']:
    eq(tag+'ci_'+m,row[m],ci.loc[(ci.left==tag)&(ci.right=='none')&(ci.metric==m),'value'].item())
   for t in [.05,.1,.15]:
    flag=q>=t;tp=yy[flag].sum();fp=flag.sum()-tp
    eq(tag+'nb'+str(t),(tp-fp*t/(1-t))/len(q),ci.loc[(ci.left==tag)&(ci.right=='none')&(ci.metric=='nb%02d'%int(100*t)),'value'].item())
   for rate in [.1,.2]:
    cnt=int(np.ceil(len(q)*rate));order=np.argsort(-q)
    if q[order[cnt-1]]!=q[order[cnt]]:
     eq(tag+'cap'+str(rate),yy[order[:cnt]].sum(),rev.loc[(rev.tag==tag)&(rev.capacity==rate),'tp'].item(),0)
 for ref in ci.loc[ci.right!='none'].itertuples():
  if ref.metric in ['auc','ap','brier','oe','cap20']:eq(ref.left+ref.right+ref.metric,r.at[ref.left,ref.metric]-r.at[ref.right,ref.metric],ref.value)
 with np.load(P/'timeupdate.npz') as file:
  ia=file['ia'];ib=file['ib']
  assert np.intersect1d(ia,ib).size==0 and np.isin(np.r_[ia,ib],te).all()
  assert d.hi.values[ia].max()<d.lo.values[ib].min()
  t=pd.read_csv(S/'timeupdate.csv')
  for row in t.itertuples():
   tag=row.tag+'_'+row.calibration;v=file[tag]
   eq(tag+'updateoe',y[ib].sum()/v.sum(),row.oe);eq(tag+'updateauc',auc(y[ib],v),row.auc)
 groups=pd.read_csv(S/'late_groups.csv')
 for key,m in [('visible1',z.visible1.values[te]==1),('no_pre',z.no_pre.values[te]==1),('measured_without1',z.no_pre.values[te]+z.visible1.values[te]==0)]:
  for tag in ['Long_stage','Nine_renal','Long_logit','Dyn_stage','Nine_logit']:
   row=groups[(groups.tag==tag)&(groups.group==key)].iloc[0]
   eq(key+tag+'obs',y[te][m].mean(),row.observed)
   eq(key+tag+'pr',aa[tag][m].mean(),row.predicted)
 old=pd.read_parquet(oldP/'cohort.parquet')
 assert np.array_equal(d.stay_id,old.stay_id) and np.array_equal(d.y,old.y)
 assert not (old.evtime<=old.t).any() and not (old.evtime>old.e).any()
 clocks=pd.read_csv(D/'renalqc/clocks.csv')
 avail=pd.read_csv(oldP/'audit.csv').set_index('rid')
 clocks['available_end']=np.maximum(clocks.available_end.to_numpy(),np.ceil(d.rid.map(avail.avail).fillna(0).values-21600)).astype(int)
 clocks['event']=(old.evtime-old.t).dt.total_seconds().fillna(-1).astype(int).astype(str).where(old.evtime.notna(),'NONE')
 clocks.to_csv(P/'clocks34.csv',index=False)
 pd.DataFrame(checks,columns='ref raw shown places scale'.split()).to_csv(P/'nums34.csv',index=False)
 pd.DataFrame(sc,columns='fold subject part'.split()).to_csv(P/'roles34.csv',index=False)
 spec=dict(run='SA-AKI-NT34',checks=[dict(profile=typ,csv='private/'+file+'34.csv',expected=num) for typ,file,num in [('numbers','nums',len(checks)),('prediction','clocks',8640),('split','roles',211421)]],evidence=['plan.md','supplement.md','kidney34.py','learn34.py','common34.py','cal34.py','clinical34.py','drift34.py','matched34.py','qc34.py']+['tables/'+p.name for p in S.glob('*.csv')])
 (D/'check34.json').write_text(json.dumps(spec),encoding='utf-8')
 print('verified',len(checks),len(sc))
 subprocess.run([sys.executable,'-I',str(Path(__file__).resolve().parents[2]/'workflow/qc.py'),'check','check34.json'],check=True)
if __name__=='__main__':run()
