from pathlib import Path
import csv, json, sys
from localcore import DYNAMIC
root=Path(sys.argv[1]);out=Path('publicsite');out.mkdir(exist_ok=True)
def tab(name):
    with open(root/(name+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rows(name,m):return [t for t in tab(name) if t.get('sample','late')=='late' and t['model']==m]
def column(x,names):return [round(float(x[t]),7) for t in names.split()]
v={}
for m in ['Direct','GRU','Ridge','RCS']:
    p=next(x for x in rows('performance',m) if x['group']=='main')
    v[m]=dict(scores=column(p,'auc ap brier predicted intercept slope train_auc'),cap={int(100*float(x['frac'])):column(x,'review tp') for x in rows('fig_capacity' if m in ['Direct','GRU'] else 'cap',m)})
    assert len(v[m]['cap'])==6
    if m in ['Direct','GRU']:
        v[m]['policy']={round(100*float(x['threshold'])):column(x,'tp fp fn tn nb') for x in rows('fig_policy',m)}
        v[m]['cal']=[column(x,'predicted observed') for x in rows('fig_calibration',m)]
        assert all(sum(y[:4])==3069 and y[0]+y[2]==273 for y in v[m]['policy'].values())
        points=[[0,0]]
        for x in rows('fig_roc_pr',m):
            a,b=column(x,'fpr recall')
            if a-points[-1][0]>0.013 or b-points[-1][1]>0.015:points.append([a,b])
        points.append([1,1]);v[m]['roc']=points
assert [v[x]['cap'][20][1] for x in v]==[208,198,202,207]
print('threshold counts',len(v['Direct']['policy']),len(v['GRU']['policy']))
v['ig']=[[round(next(float(t['abs_ig']) for t in tab('netplus_ig') if t['feature']==k and int(t['hour'])==i),6) for i in range(1,7)] for k in DYNAMIC]
v['coverage']=[[round(100*next(float(t['rate']) for t in tab('netplus_coverage') if t['panel']=='full' and t['feature']==k and int(t['hour'])==i),1) for i in range(1,7)] for k in DYNAMIC]
v['shap']=[float(x['value']) for x in tab('fig_rank')[:6]]
v['seeds']=[round(float(t['auc']),6) for t in tab('netplus_seeds') if t['model']=='main'];assert len(v['seeds'])==10
(out/'summary.json').write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
