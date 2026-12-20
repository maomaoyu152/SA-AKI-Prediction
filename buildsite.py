from pathlib import Path
import csv, json, sys
from localcore import predict,DYNAMIC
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
v['cases']=[]
for num,(age,sex,bmi,cr,base,stage,hr,map0,lac) in enumerate([(52,0,24,[.83,None,None,None,None,.85],.82,0,89,83,1.7),(71,1,27.1,[1.19,None,None,1.45,None,1.76],1.08,1,111,67,3.5),(65,0,23,[None]*6,1.03,0,99,73,2.4)]):
    sta=dict(age=age,male=sex,bmi=bmi,ht=int(num>0),hf=0,ckd=0,cirrhosis=0,dm=int(num==1))
    seq=[dict(v_HR=hr+i%3,v_MAP=map0+[0,-1,3,0,-2,2][i],v_RR=18+num*2,v_SpO2=97-num,v_Temp=37.2+num*.3) for i in range(6)]
    seq[0].update(l_lactate=lac,l_BUN=[17,32,25][num],l_WBC=11+num*2,l_K=4.1,l_Na=139,l_PLT=189,l_Hb=11.4,l_pH=7.39)
    for i,val in enumerate(cr):
        if val is not None:seq[i]['l_SCr']=val
    r=dict(base=base,source='hist',last=cr[-1],change=round(cr[-1]-cr[0],4) if cr[0]!=None else None,lag=.45 if num!=2 else None,n48=sum(x!=None for x in cr),visible1=stage)
    req=dict(static=sta,hourly=seq,renal=r)
    v['cases'].append(dict(inputs=req,scores={k:round(100*val,3) for k,val in predict(req).items()}))
(out/'summary.json').write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
print([x['scores'] for x in v['cases']])

