from pathlib import Path
import sys,os
import numpy as np,pandas as pd
from datetime import datetime
R=Path('v31');Q=R/'qc';P=R/'private';S=R/'tables'
for f in [P,Q,S,R/'figs']:f.mkdir(exist_ok=True,parents=True)
orig='age male bmi ht dm hf cirrhosis v_HR v_SBP v_DBP v_RR v_SpO2 v_Temp l_WBC l_RBC l_PLT l_Hb l_RDW l_AG l_lactate l_SCr l_PT l_PTT l_INR m_albumin m_pressor m_inotrope m_abx m_furosemide m_bicarbonate'.split()
cn='年龄 性别 体质量指数 高血压 糖尿病 心力衰竭 肝硬化 心率 收缩压 舒张压 呼吸频率 血氧饱和度 体温 白细胞 红细胞 血小板 血红蛋白 红细胞分布宽度 阴离子间隙 乳酸 肌酐 凝血酶原时间 活化部分凝血活酶时间 国际标准化比值 白蛋白输注 血管活性药 正性肌力药 抗菌药 利尿剂 碳酸氢钠'.split()
def save(df,name):
 pd.DataFrame(df).to_csv(S/(name+'.csv'),index=False,encoding='utf-8-sig')
if __name__=='__main__':
 d=pd.read_csv('private/cohort.csv');k=pd.read_csv('private/key.csv'); v=np.load('private/seq.npz')
 assert d.rid.equals(k.rid) and k.subject_id.is_unique and np.array_equal(v['rid'],d.rid)
 assert ((k.hi[d.split!='test']<=2016).all() and (k.lo[d.split=='test']>=2017).all())
 X=pd.concat([d[orig[:7]],pd.DataFrame(v['first'],columns=v['names'])],axis=1)[orig]
 assert len(orig)==len(set(orig))==len(cn)==30 and not X[orig[3:7]+orig[-6:]+['male']].isna().any().any()
 rec=pd.read_csv('summary/map.csv')
 rows=[]
 for j,(name,key) in enumerate(zip(cn,orig)):
  notes={'cirrhosis':'既往编码包含K74，可能含肝纤维化','l_PTT':'PTT记录代理，试剂未核实','bmi':'入院前一年记录，非体重','m_albumin':'输注，不用血清浓度，旧图标签未确证','m_furosemide':'限呋塞米','m_inotrope':'限多巴酚丁胺','m_abx':'实给记录，含eMAR，亦参与入组','m_pressor':'5类药，按记录判定，未见按0'}
  rows.append([name,key,notes.get(key,'既往出院编码' if 3<=j<=6 else 'V3规则'),int(X[key].isna().sum()),' '.join(rec.loc[rec.feature==key,'itemid'].astype(str))])
 save(pd.DataFrame(rows,columns=['原稿概念','feature','口径','缺失人数','itemid见映射表']), 'variables')
 keep=X.isna().sum(axis=1)<=9
 g=d.groupby(['split',keep.rename('keep')]).y.agg(['size','sum']).reset_index()
 save(g,'subsets')
 assert keep.sum()==4808 and d.loc[keep,'y'].sum()==420 and d.y.sum()==454
 assert d.event_hour[d.y.eq(1)].between(6,24,inclusive='right').all()
 print(datetime.now(),g.to_string(index=False))
 print('timing, uniqueness, rule, totals OK')
