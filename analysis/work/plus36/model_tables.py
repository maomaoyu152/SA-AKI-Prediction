"""Editable model tables. Run after compare.py and the GRU audit from the plus36 folder."""
from pathlib import Path
from clinical_style import document,add_table
from docx import Document
from docx.shared import Pt
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
def load(name):
    return pd.read_csv(R/'tables'/(name+'.csv'))
P=load('performance').set_index(['group','model'])
I=load('intervals').set_index(['group','model','metric'])
U=load('utility').set_index(['group','model','threshold'])
C=load('cap').set_index(['model','frac'])
W=load('clock_groups').set_index(['group','model'])
V=load('cv_overview').set_index('model')
assert all(j.index.is_unique for j in [P,I,U,C,W,V])
A=['Direct','GRU','Ridge','RCS']
B=A+['Simple']
L=dict(Direct='LightGBM',GRU='衰减GRU',Ridge='岭回归',RCS='样条岭回归',Simple='简式岭回归',Backup='扩展树',Offset='截距调整',Standard='标准GRU',Perm='乱序GRU',Static='静态树',Dynamic='动态树',lockedDirect='原树评分',lockedGRU='原GRU评分')
def f(x,k=3):
    assert np.isfinite(x)
    if abs(x)<1e-12:x=0.0
    return f'{x:.{k}f}'.replace('-','−')
def pct(x):
    return f(100*x,1)
def vals(r,s):
    return [f(r[t],4 if 'brier' in t else 3) for t in s.split()]
def ci(m,t,g='main',k=3):
    r=I.loc[g,m,t]
    assert r.reps==2000
    if t in P.columns:
        a=m.split('-')
        assert np.isclose(r.value,P.loc[g,a[0]][t]-(P.loc[g,a[1]][t] if len(a)==2 else 0))
    return f(r.value,k)+'\n('+f(r.lo,k)+'～'+f(r.hi,k)+')'
d=document()
target=R/'report'/'模型研究表.docx'
expected=[]
def tab(id,title,head,width,rows,note,new=True):
    head=head.split()
    assert all(len(row)==len(head) for row in rows)
    expected.append([[str(x) for x in row] for row in [head]+rows])
    t=add_table(d,'表'+str(id)+'　'+title,'',head,rows,'注　'+note,widths=width+[8306-sum(width)],newpage=new and len(expected)>1)
    if not new:
        d.paragraphs[-2].paragraph_format.space_before=Pt(10)
    return t

rows=[[L[m],ci(m,'auc'),ci(m,'ap'),ci(m,'brier',k=4),ci(m,'oe')] for m in B]
tab(3,'后期验证集各模型的区分度、预测误差与总体校准','模型 AUROC AP Brier评分 O/E',[1280,1700,1700,1900],rows,
'早期开发集4 922例，293例事件。后期验证集3 069例，273例事件（8.90%）。LightGBM为51列直接入树主模型。岭回归和限制性三次样条岭回归采用同一组输入。衰减GRU在第二阶段加入肾功能资料。简式岭回归使用10项肾功能与8项静态资料。AP为按召回率增量加权的平均精确率。O/E为观察与预计事件数之比，大于1表示总体风险低估。括号内为95%置信区间，以固定预测对后期患者进行2 000次配对自助重抽样，未计入重新拟合的变异。')
rows=[]
for m in A:
    r=P.loc['main',m]
    rows.append([L[m],f(r.train_auc),f(r.gap),pct(r.predicted),ci(m,'intercept'),ci(m,'slope'),ci(m,'logloss')])
tab(4,'拟合差距与后期验证集的校准表现','模型 拟合 差值 预测(%) 校准截距 校准斜率 对数损失',[1120,710,710,900,1620,1620],rows,
'拟合为早期拟合AUROC，差值为其减去后期AUROC，包含人群变化的影响。预测为后期平均风险。校准截距固定斜率为1单独估计，理想值为0。校准斜率与常数项共同估计，理想值为1。括号内为95%置信区间，方法同表3。后期结果在前期分析中已查看，补充比较均属探索性。',False)
pairs=[('Direct','GRU'),('Direct','Ridge'),('Direct','RCS'),('Direct','Simple'),('GRU','RCS'),('RCS','Ridge')]
labels=['主模型−GRU','主模型−岭回归','主模型−样条岭回归','主模型−简式岭回归','GRU−样条岭回归','样条岭回归−岭回归']
rows=[[s,ci(a+'-'+b,'auc',k=4),ci(a+'-'+b,'ap',k=4),ci(a+'-'+b,'brier',k=5)] for s,(a,b) in zip(labels,pairs)]
tab(5,'后期验证集模型间的配对性能差异','比较 ΔAUROC ΔAP ΔBrier评分',[1750,2070,2070],rows,
'主模型为LightGBM，GRU指衰减GRU。均为前者减后者。AUROC及AP差值为正、Brier评分差值为负时，前者在相应指标上表现较好。括号内为配对95%置信区间，方法同表3。多项比较未校正，区间跨零不能证明等效。')
rows=[[L[m],*vals(V.loc[m],'fit auc gap ap brier oe slope')] for m in B+['Static','Dynamic']]
tab('S12','全队列重复交叉验证的拟合与折外表现','模型 拟合 折外 差值 AP Brier评分 O/E 校准斜率',[1330,950,950,950,850,1150,950],rows,
'全队列8 640例，609例事件。报告3次重复五折交叉验证共15个外折的均值。拟合与折外两列均为AUROC，差值为拟合减折外，其余为折外指标。静态树与动态树为另加肾功能第二阶段的对照模型。GRU各外折集成3个种子，时间验证集成10个种子。全队列包含后期患者，不能视为独立的外部验证。',False)
rows=[]
for g,n in [('H','2 858/179'),('H0','2 652/140'),('V0','2 410/119')]:
    for m in A+['lockedDirect','lockedGRU']:
        r=P.loc[g,m]
        assert f'{int(r.n):,}/{int(r.events)}'.replace(',',' ')==n
        rows.append([g,L[m],f(r.train_auc) if m in A else '—',*vals(r,'auc ap brier oe slope')])
tab('S13','按预测时点可见肌酐限制人群后的重训与原评分对照','人群 模型 拟合 AUROC AP Brier评分 O/E 校准斜率',[690,1540,940,1060,880,1100,890],rows,
'拟合列为各限制组早期拟合AUROC。其余指标均在同组后期患者中计算。原评分沿用全早期开发集的模型，故不列限制组拟合值。预测时点T为入ICU后6 h。H排除本次住院截至T可见的最新肌酐达到参考值2倍或4 mg/dL者。H0再排除已见1期者，保留无同次合格结果者。V0进一步要求有本次住院可见值。\n早期人数/事件数依次为4 591/160、4 390/129、3 912/116，后期依次为2 858/179、2 652/140、2 410/119。后期V0中40例在迟报结果返回后可回溯判为1期，其中13例有事件。另有360例的末次可见值取自入ICU前。这两类可能重叠。各组均沿用首次合格入住。')
rows=[]
for g in ['H','H0','V0']:
    for m in ['Direct','GRU']:
        a=m+'-locked'+m
        rows.append([g,L[m],ci(a,'auc',g,4),ci(a,'ap',g,4),ci(a,'brier',g,5)])
tab('S14','限制人群后重训相对原评分的配对差异','人群 模型 ΔAUROC ΔAP ΔBrier评分',[600,1180,2070,2070],rows,
'分组见表S13。差值为限制人群重训模型减去原模型在同一批后期患者中的结果。括号内为配对95%置信区间，方法同表3。')
rows=[]
for g,lab in [('H_stage1','可见1期'),('H_visible0','有值未见1期'),('H_unknown','无合格值')]:
    for m in ['Direct','GRU','RCS']:
        r=P.loc[g,m]
        rows.append([lab,L[m],f'{r.n:.0f}/{r.events:.0f}',pct(r.predicted),*vals(r,'auc ap brier oe')])
tab('S15','H组重训模型按预测时点肌酐信息分层的后期表现','分层 模型 人数/事件 预测(%) AUROC AP Brier评分 O/E',[1320,1290,1070,920,980,830,1070],rows,
'本表在H组训练完成后分层评价。预测列为平均预测风险。“有值未见1期”患者与V0后期人群一致，本表使用H组训练的模型。无合格值指同次住院截至T无合格可见结果，仅21例事件，结果仅作描述。',False)
rows=[]
for h in [.05,.10,.15]:
    for m in A:
        r=U.loc['main',m,h]
        assert r.tp+r.fp==r.review and r.tp+r.fn==273 and r.tn+r.fp==2796
        rows.append([f'{h:.0%}',L[m],*[str(int(r[t])) for t in ['review','tp','fp','fn']],*[pct(r[t]) for t in ['sensitivity','specificity','ppv']],f(r.NB,4)])
tab('S16','后期验证集各风险阈值下的复核负担与净获益','阈值 模型 复核 命中 误报 漏报 敏感度 特异度 PPV 净获益',[640,1280,700,680,680,680,900,900,760],rows,
'风险达到阈值即复核。复核、命中、误报及漏报均为例数。敏感度、特异度及阳性预测值（PPV）为百分数。净获益为命中数减去按阈值优势加权的误报数后除以总人数。仅为回顾性模拟。')
rows=[]
for p in [.05,.10,.20,.30,.40,.50]:
    rows.append([f'{p:.0%}',str(int(C.loc['Direct',p].review))]+[pct(C.loc[m,p].capture)+'/'+pct(C.loc[m,p].ppv) for m in A])
tab('S17','固定复核容量下的事件捕获率与阳性预测值','容量 复核例数 LightGBM 衰减GRU 岭回归 样条岭回归',[800,1100,1600,1600,1600],rows,
'各模型列为事件捕获率/阳性预测值（%）。后期患者按风险降序排列，复核人数向上取整，边界同分按比例计入。前20%对应614人。容量限制与固定概率阈值代表不同复核方案。',False)
rows=[[L[m],ci(m,'nb05',k=4),ci(m,'nb10',k=4),ci(m,'nb15',k=4),ci(m,'capture20')] for m in A]
tab('S18','不同阈值下的净获益及前20%复核的事件捕获率','模型 净获益(5%) 净获益(10%) 净获益(15%) 捕获率',[1240,1810,1810,1810],rows,
'捕获率以比例表示。括号内为95%置信区间，方法同表3。')
rows=[[s,ci(a+'-'+b,'nb05',k=4),ci(a+'-'+b,'nb10',k=4),ci(a+'-'+b,'nb15',k=4)] for s,(a,b) in zip(labels,pairs)]
tab('S19','不同概率阈值下模型间的净获益差异','比较 Δ净获益(5%) Δ净获益(10%) Δ净获益(15%)',[1730,2190,2190],rows,
'前者减后者，正值表示前者在指定代价假设下净获益较高。括号内为配对95%置信区间。按前20%复核时，主模型与衰减GRU的捕获率差为3.66个百分点（95%置信区间−0.38～7.32个百分点）。这些差异不能解释为实际治疗获益。',False)
rows=[]
for g,lab in [('in_icu','入ICU后'),('pre_icu_only','仅入ICU前'),('unseen','无合格值')]:
    for m in ['Direct','GRU','RCS','Backup','Offset']:
        r=W.loc[g,m]
        assert np.isclose(r.obs/r.pred,r.oe)
        rows.append([lab,L[m],f'{r.n:.0f}/{r.events:.0f}',pct(r.obs),pct(r.pred),*vals(r,'oe brier')])
tab('S20','按同次住院末次可见肌酐的采样时点分层评价预测偏差','采样时点 模型 人数/事件 观察(%) 预测(%) O/E Brier评分',[1340,1380,1270,1040,1040,1000],rows,
'三层互斥。观察与预测分别为后期事件率和平均预测风险。无合格值指本次住院截至T没有合格可见肌酐，并不排除已有采样。该层有67例存在窗口内采样记录但未见合格结果（11例事件），另175例无相应采样记录（10例事件）。\n扩展树（Backup）保留原51列，对全体增加3列，分别为肌酐水平、与参考值的比值及距T时间的对数变换。无同次合格值时，采用入ICU前7天内采样且截至T可见的最新既往值。后期242例均有备选值。截距调整仅对无合格值者应用早期折外估得的分组截距偏移。')
rows=[]
for g,lab in [('main','全体'),('visible','有合格值'),('unseen','无合格值')]:
    for a in ['Backup','Offset']:
        m=a+'-Direct'
        rows.append([lab,L[a],ci(m,'auc',g,4),ci(m,'brier',g,4),ci(m,'oe',g,3)])
tab('S21','替代肌酐与截距调整相对主模型的后期配对差异','人群 方法 ΔAUROC ΔBrier评分 ΔO/E',[1040,1100,2070,2070],rows,
'各方法减去原LightGBM，括号内为配对95%置信区间。截距平移不改变组内排序。有合格值组共2 827例、252例事件。无合格值组中两种方法的O/E均仍大于1。')
s=load('update36_strategies')
rows=[]
for r in s[(s.period=='late')&(s.version=='locked')&s.threshold.notna()].itertuples():
    name=dict(score_all='全体评分',visible_review_only='仅复核有值者',manual_all_unscored='无值者均复核')[r.strategy]
    rows.append([f'{r.threshold:.0%}',name,*[str(int(x)) for x in [r.review,r.tp,r.fp,r.missed]],pct(r.sensitivity),pct(r.ppv),f(r.nb,4)])
assert len(rows)==9
tab('S22','缺少同次住院合格可见肌酐时的复核策略比较','阈值 策略 复核 命中 误报 漏报 敏感度 PPV 净获益',[740,1600,810,740,740,740,920,840],rows,
'使用原LightGBM，后期全体3 069例为共同评价人群。有值者均按阈值复核，无值者分别按模型评分、不予复核或一律复核。例数与百分数口径同表S16。',False)
rows=[[L[m],ci(m,'auc'),ci(m,'ap'),ci(m,'brier',k=4),ci(m,'oe')] for m in ['GRU','Standard','Perm','Dynamic','Static']]
tab('S23','衰减GRU及其时序对照模型的后期验证结果','模型 AUROC AP Brier评分 O/E',[1280,1700,1700,1900],rows,
'均使用肾功能第二阶段。乱序GRU将每名患者的6个小时块随机置换，测量值与计数同步置换，在训练和评价时均应用。括号内为95%置信区间。')
rows=[[L[m],ci('GRU-'+m,'auc',k=5),ci('GRU-'+m,'ap',k=5),ci('GRU-'+m,'brier',k=5)] for m in ['Standard','Perm','Dynamic']]
tab('S24','衰减GRU相对标准网络、乱序网络及动态树的配对差异','对照模型 ΔAUROC ΔAP ΔBrier评分',[1180,2370,2370],rows,
'衰减GRU减去对照模型，括号内为配对95%置信区间。乱序比较保留了监测频次及第二阶段信息，不能单独证明时序带来增益。',False)
se=load('netplus_seeds')
rows=[]
for g in ['main','H','H0','V0','CP']:
    x=se.loc[se.model==g]
    assert x.seed.nunique()==len(x)==10
    rows.append([('主分析' if g=='main' else g),*[f(x[m].mean(),4)+'±'+f(x[m].std(),4) for m in ['auc','ap','brier']],f(x.auc.min(),4)+'～'+f(x.auc.max(),4)])
tab('S25','衰减GRU单种子后期验证表现的变异','模型组 AUROC AP Brier评分 AUROC范围',[940,1820,1820,1820],rows,
'各组分别使用3101至3110共10个种子，报告均值±样本标准差及最小至最大值。同组共享冻结的肾功能第二阶段参数。CP为另留保形校准集的模型。该变异不覆盖重新抽取开发样本带来的不确定性。')
ig=load('netplus_ig')
igc=load('netplus_ig_context')
den=ig.abs_ig.sum()+igc.abs_ig.sum()
assert np.allclose(ig.abs_ig,ig[['value','mask','elapsed','count']].sum(axis=1))
rows=[]
for h,x in ig.groupby('hour'):
    rows.append([str(h),*vals(x.sum(numeric_only=True),'value mask elapsed count abs_ig'),pct(x.abs_ig.sum()/den)])
for g,lab in [('static','网络静态项'),('renal','肾功能二阶段')]:
    v=igc.loc[igc.role==g].abs_ig.sum()
    rows.append([lab,*['—']*4,f(v),pct(v/den)])
tab('S26','后期患者衰减GRU集成模型的分时归因','小时或模块 数值 掩码 时间间隔 计数 合计 占比(%)',[1550,1030,1030,1210,1030,1130],rows,
'后期3 069例。动态和静态输入按平均绝对积分梯度求和，肾功能第二阶段按相对训练均值的线性贡献分解。合计以对数优势为单位，占比分母为全部通道的绝对贡献之和。参考输入采用静态标准化零点和序列全未测状态。归因受参考点与编码影响，不能解释为性能增益或因果效应。',False)
rows=[]
cp=load('conformal').set_index(['model','nominal'])
for v in [.75,.80,.85,.90,.95]:
    for m in A:
        r=cp.loc[m,v]
        assert np.isclose(r.single+r.double+r["empty"],1) and np.isclose(r.positive*273+r.negative*2796,3069*r.overall)
        rows.append([f'{v:.0%}',L[m],*[pct(r[t]) for t in 'overall negative positive single double empty single_accuracy'.split()]])
tab('S27','四种模型类别条件保形预测的后期经验覆盖率与预测集构成','名义 模型 总体 非事件 事件 单元素 双元素 空集 准确率',[730,1300,870,950,810,910,910,810],rows,
'均为百分数。每种模型从早期样本中独立留出相同的985例（59例事件）作保形校准，余3 937例用于训练及模型内部校准。后期验证集3 069例。前三项覆盖率分别按全体、非事件及事件患者计算。预测集构成以全体为分母，准确率只在单元素预测集中计算。存在年代分布变化，不能保证后期达到名义覆盖率。')
d.save(target)
saved=Document(target)
assert len(expected)==len(saved.tables)
for t,ref in zip(saved.tables,expected):
    assert [[c.text for c in row.cells] for row in t.rows]==ref
print(len(expected),'tables',sum(len(row) for tab in expected for row in tab),'verified cells')
