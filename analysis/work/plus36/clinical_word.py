"""Reproduce standalone manuscript-style tables from aggregate CSV, using python-docx."""
from clinical_style import document,add_table
from clinical import BIN,FILE,R,Q,T,save
from pathlib import Path
import pandas as pd,numpy as np
import json
L=dict(age='年龄（岁，x̄±s）',male='男性',dm='糖尿病',hf='心力衰竭',ht='高血压',ckd='慢性肾脏病',cirrhosis='肝硬化',bmi='BMI（kg/m²）',
       v_HR='心率（次/min）',v_SBP='收缩压（mmHg）',v_DBP='舒张压（mmHg）',v_MAP='平均动脉压（mmHg）',v_RR='呼吸频率（次/min）',
       v_SpO2='SpO₂（%）',v_Temp='体温（℃）',l_WBC='白细胞（10⁹/L）',l_RBC='红细胞（10¹²/L）',l_PLT='血小板（10⁹/L）',
       l_Hb='血红蛋白（g/dL）',l_RDW='红细胞分布宽度（%）',l_AG='阴离子间隙（mmol/L）',l_lactate='乳酸（mmol/L）',
       l_SCr='血肌酐（mg/dL）',l_PT='PT（s）',l_PTT='PTT（s）',l_INR='INR',l_albumin='白蛋白（g/dL）',l_BUN='尿素氮（mg/dL）',
       l_K='血钾（mmol/L）',l_Na='血钠（mmol/L）',l_TBil='总胆红素（mg/dL）',l_HCO3='碳酸氢盐（mmol/L）',l_glucose='血糖（mg/dL）',
       l_Cl='血氯（mmol/L）',l_pH='pH值',l_pCO2='PCO₂（mmHg）',l_Hct='血细胞比容（%）',m_abx='抗菌药物',
       m_pressor='升压药',m_inotrope='正性肌力药',m_albumin='白蛋白输注',m_furosemide='呋塞米',m_bicarbonate='碳酸氢钠',
       reference_cr='参考肌酐（mg/dL）',visible1='T时已见AKI 1期',no_visible_cr='同次住院未见肌酐',early='回溯检出AKI 1期',no_stage='T前无分期记录',
       sofa='改良SOFA（分）',sofa_nonrenal='非肾SOFA（分）',hist='历史参考值',week='近7 d参考值',first='首值作参考',
       actual='给药记录配对',verified='核验医嘱配对',dispensed='急诊取药配对',pre_n='T前肌酐时点数',follow_n='T后肌酐时点数',
       y='重度AKI',stage2='最高分期为2期',stage3='最高分期为3期',krt='KRT记录',death24='24 h内死亡',
       transfer24='24 h前转出ICU',icu_death='ICU内死亡',hosp_death='院内死亡',icu_days='ICU住院时间（d）',
       hosp_days='总住院时间（d）',icu_days_aligned='时序一致组ICU天数',hosp_days_aligned='时序一致组住院天数',
       hours_to_event='T至首次事件（h）',miss30='原30项缺失数',miss37='非治疗37项缺失数')
D={'all':'总体','dev':'开发集','late':'后期验证集','dated':'可分年代','uncertain':'年代未定','event':'记录重度AKI',
   'no_event':'未记录重度AKI','unknown':'结局不明','old30_retained':'缺失≤30%','old30_excluded':'缺失＞30%',
   'noTx37_retained':'缺失≤30%','noTx37_excluded':'缺失＞30%','death24':'24 h内死亡','transfer':'24 h前转出',
   'competing':'竞争死亡','limited':'观察不足','complete_survivor':'末6 h复测','actual_only':'给药配对','verified_order':'核验医嘱','ed_only':'急诊取药'}
def num(i):
    return format(int(i),',').replace(',','\u00a0')
def pct(x,n,dp=1):
    return f'{num(x)}（{100*x/n:.{dp}f}）' if n else '—'
def show(r,c,inv=False):
    if not r.nonmissing:return '—'
    if c in BIN:return pct(r.nonmissing-r.count_one if inv else r.count_one,r.nonmissing)
    if c=='age':return f"{r['mean']:.1f}±{r.sd:.1f}"
    dp=2 if c=='l_pH' else 0 if c in 'v_HR v_SBP v_DBP v_MAP v_RR v_SpO2 l_PLT l_Na l_Cl l_glucose l_BUN l_HCO3 l_AG l_pCO2 pre_n follow_n miss30 miss37 sofa sofa_nonrenal'.split() else 1
    xs=[f'{x:.{dp}f}' for x in [r['median'],r.q25,r.q75]]
    return f'{xs[0]}（{xs[1]}，{xs[2]}）'
def build():
    doc=document()
    tb=pd.read_csv(FILE('baseline')).set_index(['panel','feature']).sort_index()
    sd=pd.read_csv(FILE('smd')).set_index(['ref','group','feature']).smd.sort_index()
    flow=pd.read_csv(FILE('flow'))
    tables=[]
    def put(title,heads,rows,note,widths=None):
        if title.startswith(('表S9　','表S11　')):doc.add_paragraph()
        add_table(doc,title,'',heads,rows,'注　'+note,widths,newpage=bool(tables) and not title.startswith(('表S9　','表S11　')))
        tables.append([title,heads,rows,'注　'+note])
    def panel(title,groups,cols,note,smd=False,split=False,miss=False):
        groups=groups.split()
        rows=[]
        heads=['变量']+[D[g]+'\n（n＝'+num(tb.loc[(g,'age'),'total'])+'）' for g in groups]
        if smd:heads.append('SMD')
        for c in cols.split():
            if smd:
                value=sd.loc[groups[-2],groups[-1],c]
                tail=[f'{abs(value):.3f}' if pd.notna(value) and not (groups[-1]=='event' and c in ['krt','stage2','stage3','hours_to_event']) else '—']
            else:tail=[]
            label=L[c]
            values=[tb.loc[(g,c)] for g in groups]
            if miss:
                rows.append([label]+[pct(a.missing,a.total) for a in values])
            elif split and c in BIN and c not in ['visible1','no_visible_cr'] and not c.startswith('m_'):
                rows.append([('性别' if c=='male' else label)+'〔例（%）〕']+['']*len(groups)+tail)
                for i,k in enumerate(['女','男'] if c=='male' else ['否','是']):
                    rows.append(['　'+k]+[show(r,c,not i) for r in values]+([''] if smd else []))
            else:rows.append([label]+[show(r,c) for r in values]+tail)
        w={5:([2310,1730,1730,1730,806] if smd else [1930,1594,1594,1594,1594]),4:[2240,2022,2022,2022] if not smd else [2600,2320,2320,1066]}[len(heads)]
        put(title,heads,rows,note,w)
    bio='age male bmi ht dm hf ckd cirrhosis'
    vit='v_HR v_SBP v_DBP v_MAP v_RR v_SpO2 v_Temp'
    lab='l_WBC l_RBC l_PLT l_Hb l_RDW l_Hct l_AG l_lactate l_SCr l_PT l_PTT l_INR l_albumin l_BUN l_K l_Na l_TBil l_HCO3 l_glucose l_Cl l_pH l_pCO2'
    med='m_abx m_pressor m_inotrope m_albumin m_furosemide m_bicarbonate'
    common='age male dm hf ckd sofa reference_cr early'
    short=common+' no_visible_cr v_HR v_MAP v_RR l_SCr l_BUN l_lactate'
    out='y krt death24 transfer24 icu_death hosp_death icu_days hosp_days'
    fmt='年龄为均数±标准差，其他连续或计数指标为M（Q₁，Q₃），分类变量为例（%）。'
    sdnote='SMD为末两组标准化差异绝对值。'
    panel('表1　开发集与后期验证集的基线资料比较','all dev late',f'{bio} {vit} {lab} {med} sofa reference_cr visible1 no_visible_cr',
          fmt+sdnote+'总体含年代未定649例。T为入ICU后6 h。生命体征与化验取0～6 h可用首值，表S2列示缺失数。治疗记录仅作描述，主模型未纳入。病史为此前住院编码，未检出编码归为否。',True,True)
    panel('表2　按是否记录重度AKI分组的临床特征与预后','all no_event event',
          common+' no_visible_cr l_SCr l_BUN l_lactate visible1 no_stage follow_n stage2 stage3 krt hours_to_event '+out.split('krt ')[1]+' icu_days_aligned hosp_days_aligned',
          fmt+sdnote+'重度AKI按入ICU后＞6～24 h的肌酐或肾脏替代治疗（KRT）记录判定。T为入ICU后6 h。KRT属于判据。记录时长从相应入科或入院起算，时序一致组限ICU区间包含于住院区间者（总体7 034例，两组分别6 679、355例）。死亡会截短时长。横线代表不适用。',True)
    panel('表S1　年代未定者与可分年代者的比较','all dated uncertain',short+' hist week first actual verified dispensed '+out,
          fmt+sdnote+'年代未定含跨2017年边界646例及推算区间无效3例，保留其总体描述。',True)
    panel('表S2　按年代分组的早期变量缺失情况〔例（%）〕','all dev late uncertain','bmi '+vit+' '+lab,
          '分母为各组总人数，按T时可用的测量值统计。未列出的年龄、性别及编码变量无缺失。既往诊断和治疗通道未检出记为0，仍可能漏记。BMI取住院前365 d内最近有效记录。',miss=True)
    panel('表S3　旧稿30项代理指标的缺失比例与临床特征','all old30_retained old30_excluded',
          short+' miss30 visible1 pre_n follow_n '+out,fmt+sdnote+'在重建队列内模拟排除。30项中缺失至少10项归入高缺失组，6个治疗通道无记录记0。完整映射见汇总表05。两组均保留于研究。',True)
    panel('表S4　去除治疗变量后的37项缺失比例与临床特征','all noTx37_retained noTx37_excluded',
          short+' miss37 visible1 pre_n follow_n '+out,fmt+sdnote+'37项中缺失至少12项归入高缺失组。两组均保留于研究。',True)
    panel('表S5　可判定与结局不明患者的比较','all unknown',bio+' sofa sofa_nonrenal reference_cr hist week first actual verified dispensed early visible1 no_stage pre_n follow_n transfer24 icu_death hosp_death icu_days hosp_days',
          fmt+sdnote+'总体为可判定的8 640例。另1 116例在T后至24 h无可用复测、KRT或死亡记录，不计入非事件。既往病史依据本次入院前已出院记录。',True)
    panel('表S6　死亡、提前转出与观察不足患者的特征','death24 transfer limited complete_survivor',
          'age male dm hf ckd sofa reference_cr visible1 pre_n follow_n y krt icu_death hosp_death icu_days hosp_days',
          fmt+'前两列重叠1例，24 h死亡者中34例先记录事件。后两列限24 h未记录死亡且无重度记录者，末6 h复测组还需住院至24 h，余者为观察不足。')
    panel('表S7　按疑似感染证据来源分组的特征','actual_only verified_order ed_only',
          short+' visible1 pre_n follow_n '+out,fmt+'按首次符合时序的配对分组。给药配对取已记录给药，核验医嘱与急诊取药仅在缺少合格给药配对时替代，无法确认实际给药。')
    rules=['年龄18～89岁','T时存活且仍在ICU','培养及抗菌药证据配对','器官功能异常满足时窗','无既往终末期肾病编码','T时及以前无KRT','有参考肌酐','索引前无AKI','T时及以前无重度AKI','每人首次符合条件','结局可判定','年代可归组']
    put('表S8　逐步纳排与分析人群构成',['保留条件','进入','本步排除','保留','独立人数'],
        [[label,*[num(r[c]) for c in ['incoming','excluded','remaining','unique_people']]] for label,(_,r) in zip(rules,flow.iterrows())],
        '自首项至第9项按入住记录计，第10项完成去重。独立人数为各步保留的不同患者数。8 640例用于总体描述，7 991例参与年代分析。',[2906,1350,1350,1350,1350])
    a=pd.read_csv(FILE('renal_baseline')).iloc[0]
    rows=[]
    for k,n,c in [('主规则','primary_same',None),('0～6 h首值','first_acute','first'),('0～6 h最低值','min_acute','min'),('最低值、去急性门槛','min_no_acute','proxy')]:
        rows.append([k,num(a.comparable),pct(a[n],a.comparable,2),num(a['lost_'+c]) if c else '—',num(a['added_'+c]) if c else '—'])
    put('表S9　固定同一可比较人群后改变参考肌酐规则',['判定规则','人数','事件〔例（%）〕','转阴','转阳'],rows,
        '限有0～6 h可见首值者。转阴、转阳相对同一批人的主规则。均保留KRT判据，未改变入组及索引前排除。最后一行仅模拟取消急性变化证据的影响。',[2450,1200,1956,1350,1350])
    u=pd.read_csv(FILE('renal_urine')).iloc[0]
    rows=[[l,*[num(u[k]) for k in columns]] for l,columns in [('终点位于T后',['assessable','assessable_legacy','low12','uo_only','union_pos']),
            ('全窗位于T后',['post6_assessable','post6_known_event','post6_low','post6_only','post6_union'])]]
    put('表S10　严格记录条件下的12 h尿量补充分析（例）',['尿量窗口','可评价','原事件','低尿量','仅低尿量','并集'],rows,
        '仅纳入体重可信、仅用留置尿管记录且连续12个整小时间隔的患者。原事件为肌酐或KRT事件。并集只描述该亚组，不能外推至全体。',[2206,1220,1220,1220,1220,1220])
    c=pd.read_csv(FILE('competing')).query("panel=='all'")
    put('表S11　T后不同随访处理下的竞争事件累积发生率',['随访规则','T后（h）','在险人数','重度AKI（%）','死亡（%）','出院（%）'],
        [[dict(recorded='按记录',last_lab='末检删失',death_flag='死亡标志优先')[r.rule],num(r.afterT),num(r.at_risk),f'{100*r.aki:.2f}',f'{100*r.death:.2f}',f'{100*r.exit_no_death_in_window:.2f}' if r.rule!='last_lab' else '—'] for r in c.itertuples()],
        'Aalen–Johansen估计。无先发重度AKI时，按时刻将死亡及窗内出院分为两类竞争事件。死亡标志优先情景将4例死亡标志阳性但窗内无死亡时间的提前出院者改计为出院时死亡。末检删失情景对无事件且无死亡者按末次肌酐删失，终点仅6人在险，尾部结果极不稳定。',[1540,1100,1200,1666,1400,1400])
    doc.save(R/'report/临床研究表.docx')
    return tables
if __name__=='__main__':
    tables=build()
    print('Tables',len(tables),[len(a[2]) for a in tables])
