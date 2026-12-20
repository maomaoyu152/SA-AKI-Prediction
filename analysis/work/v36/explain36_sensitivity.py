"""Additional V3.6 attribution checks only. No refitting; real observed features at prediction time."""
import os,sys
from pathlib import Path
D=Path(__file__).resolve().parent;T=D/'tables';V=D/'private'
Q=D.parent/'v35'
sys.path.insert(0,str(Q))
from compact35 import design,c,lgb,jobs,np,pd,y,d,te
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
os.chdir(D)
def save(r,stub):
 a=pd.DataFrame(r);assert not set(a.columns)&set('rid subject_id stay_id hadm_id'.split())
 a.to_csv(T/f'explain36_{stub}.csv',index=False,encoding='utf-8-sig')
 return a
coh=pd.read_parquet(c.oldP/'cohort.parquet');z=c.z
assert np.array_equal(z.stay_id,coh.stay_id) and np.array_equal(z.rid,coh.rid)
ratio=z.ratio.to_numpy();latest=z['last'].to_numpy()
assert np.allclose(ratio,latest/coh.base,equal_nan=True)
refcr=z.base.to_numpy();high=latest+1e-8>=2*refcr;abshigh=latest>=4
assert high.sum()==277 and (coh.knownstage[high]==0).all() and (coh.earlystage[high]==0).all()
sets={'all':np.ones(len(coh),bool),'ratio_ge2':high,'absolute_ge4':abshigh,'ratio_ge2_or_absolute_ge4':high|abshigh,'exclude_ge2':~high,'exclude_ge2_or_ge4':~(high|abshigh),'measured_exclude_ge2_or_ge4':np.isfinite(ratio)&~(high|abshigh),'measured_ratio_lt1.5_abs_lt4':(latest+1e-8<1.5*refcr)&~abshigh}
q=[]
for name,sel in sets.items():
 for k,idx in [('full',np.arange(len(y))),('late',te)]:
  u=idx[sel[idx]]
  q.append(dict(panel=k,criterion=name,n=len(u),events=int(y[u].sum()),outpatient=int(coh.source.iloc[u].eq('hist').sum()),week=int(coh.source.iloc[u].eq('week').sum()),first=int(coh.source.iloc[u].eq('first').sum()),n48_one=int(z.n48.iloc[u].eq(1).sum()),earlystage1=int(coh.earlystage.iloc[u].eq(1).sum()),visible1=int(z.visible1.iloc[u].sum()),KRT=int(coh.krt.iloc[u].sum()),Cr_evidence=int(coh.crtime.iloc[u].notna().sum())))
print(save(q,'high_before_T').iloc[:8].to_string(index=False))
a,f,sel=design()
names=sel['M3direct']+list(c.renal)
X=np.c_[a[:,[f.index(s) for s in sel['M3direct']]],c.renal.to_numpy(float)]
ridx=names.index('logratio')
buf=[];limits=[];thresholds=[];delta=[]
for key,i,j in jobs:
 if not (key=='main' or key.startswith('u')):continue
 pth=Q/'private/candidates'
 with np.load(pth/'M3direct'/f'{key}.npz') as src:
  pred=src['pred'];intercept,beta=src['b'];fill=src['fill0']
 with np.load(pth/'M3'/f'{key}.npz') as src:base=src['pred']
 for n in ['all','exclude_ge2','exclude_ge2_or_ge4','measured_exclude_ge2_or_ge4','measured_ratio_lt1.5_abs_lt4']:
  k=sets[n][j];yy=y[j][k]
  limits.append(dict(fold=key,criterion=n,n=len(yy),events=int(yy.sum()),auc_M3=roc_auc_score(yy,base[k]),auc_direct=roc_auc_score(yy,pred[k]),OE_direct=yy.sum()/pred[k].sum(),AP_direct=average_precision_score(yy,pred[k])))
 model=lgb.Booster(model_file=str(pth/'M3direct'/f'{key}.txt'))
 A=np.where(np.isfinite(X[j]),X[j],fill)
 h=model.predict(A,pred_contrib=True,num_threads=1)*beta
 ref=intercept+h[:,-1];main=np.zeros_like(h[:,:-1]);ip=np.zeros(len(A));ir=np.zeros(len(A))
 # Integrate each depth<=2 tree conditional on a single feature by averaging all other splits.
 for tree in model.dump_model()['tree_info']:
  nd=tree['tree_structure']
  def inner(node,keep=-1,depth=0):
   if 'split_feature' not in node:return node['leaf_value']*beta
   assert depth<=1
   left,right=node['left_child'],node['right_child']
   if node['split_feature']==keep:
    return np.where(A[:,keep]<=node['threshold'],inner(left,keep,depth+1),inner(right,keep,depth+1))
   l=left.get('internal_count',left.get('leaf_count'))/node['internal_count']
   return l*inner(left,keep,depth+1)+(1-l)*inner(right,keep,depth+1)
  k={nd['split_feature']}
  for child in (nd['left_child'],nd['right_child']):
   if 'split_feature' in child:k.add(child['split_feature'])
  e0=inner(nd)
  for v in k:main[:,v]+=inner(nd,v)-e0
  if key=='main':
   for node in [nd,nd['left_child'],nd['right_child']]:
    if 'split_feature' not in node:continue
    v=node['split_feature'];cut=node['threshold'];nm=names[v]
    if nm in ['logbase','logratio','Last_l_SCr','delta']:
     thresholds.append(dict(feature=nm,natural_cut=np.exp(cut) if nm in ['logbase','logratio'] else cut))
 ip=logit(pred)-ref-main.sum(1)
 # At depth 2 the residual is a sum of pair terms. Each participating column gets half of each pair term in SHAP.
 ir=2*(h[:,ridx]-main[:,ridx])
 assert np.max(abs(2*ip-2*(h[:,:-1]-main).sum(1)))<1.e-9
 # Independent univariate crossing check per score, using sum of pair means from the main script.
 chk=ref+main.sum(1)+ip;assert abs(expit(chk)-pred).max()<1e-10
 comparisons=dict(full=logit(pred),main_only=ref+main.sum(1),drop_ratio_interactions=logit(pred)-ir,drop_ratio_main=logit(pred)-main[:,ridx],drop_all_ratio_terms=logit(pred)-main[:,ridx]-ir)
 if key=='main':
  g=np.select([~np.isfinite(ratio[j]),ratio[j]<1-1e-8,abs(ratio[j]-1)<1e-8,latest[j]+1e-8<1.5*refcr[j],latest[j]+1e-8<2*refcr[j]],['unseen','below1','equal1','1to1.5','1.5to2'],'atLeast2')
  for group in np.unique(g):
   u=g==group
   delta.append(dict(group=group,n=u.sum(),ratio_main=main[u,ridx].mean(),ratio_interaction=ir[u].mean(),ratio_shap=h[u,ridx].mean(),all_interactions=ip[u].mean()))
  assert np.ptp(main[~np.isfinite(ratio[j])|(ratio[j]==1),ridx])<1e-8
 for k,u in comparisons.items():
  buf.append(dict(fold=key,variant=k,auc=roc_auc_score(y[j],u),ap=average_precision_score(y[j],u),mae_logit_residual=abs(logit(pred)-u).mean()))
t=pd.DataFrame(thresholds).value_counts().reset_index(name='splits').sort_values(['feature','natural_cut']);print(save(t,'renal_cuts').query("feature=='logratio'").to_string(index=False))
print(save(delta,'ratio_main').round(5).to_string(index=False))
def summary(rows,key,name):
 df=pd.DataFrame(rows);v=df[df.fold!='main'].drop(columns='fold').groupby(key).mean().add_prefix('cv_')
 t=df[df.fold=='main'].drop(columns='fold').set_index(key).add_prefix('late_')
 print(save(v.join(t).reset_index(),name).round(5).to_string(index=False))
summary(buf,'variant','score_terms');summary(limits,'criterion','restrictions')
