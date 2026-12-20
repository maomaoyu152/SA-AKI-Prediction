"""根据 36 张汇总表绘制 8 幅正文图和 10 幅补图。

在仓库根目录运行 reproduce.py --plot --workspace <工作区>。
入口脚本将汇总表放入 plot/汇总数据，在 plot/output 中写入 PNG 和 PDF，
并在其 TIFF 子目录中保存 600 dpi、白底 RGB、LZW 无损压缩的 TIFF 文件。
"""
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
BASE=Path(__file__).resolve().parent
DATA={
  "clinical_flow": "01 逐步纳排和独立排除人数",
  "clinical_baseline": "02 人群基线和结局",
  "clinical_groups": "03 临床分组及随访",
  "clinical_smd": "04 组间标准化差异",
  "clinical_mapping": "05 缺失指标对应关系",
  "clinical_competing": "06 竞争事件和末次观察",
  "clinical_renal_baseline": "07 参考肌酐与判定变动",
  "clinical_renal_urine": "08 尿量补充分析",
  "cv_overview": "09 重复交叉验证",
  "performance": "10 主分析和限制人群表现",
  "intervals": "11 置信区间与模型配对差异",
  "utility": "12 风险阈值和复核负担",
  "cap": "13 固定容量下的事件捕获",
  "newfits": "14 新拟合模型各折结果",
  "learning": "15 训练样本量与性能",
  "clock_groups": "16 按肌酐采样和回报时间分层",
  "conformal": "17 类别条件保形预测",
  "set_profiles": "18 预测集合与临床特征",
  "set_sizes": "19 预测集合构成",
  "netplus_verify": "20 时序模型重训和复算",
  "netplus_seeds": "21 时序模型不同随机种子的表现",
  "netplus_curve": "22 时序模型逐轮训练记录",
  "netplus_coverage": "23 小时测量覆盖率",
  "netplus_ig": "24 时序模型逐时积分梯度",
  "netplus_ig_context": "25 静态及肾功能归因",
  "netplus_ig_check": "26 归因加和检验",
  "netplus_ig_convergence": "27 归因数值积分收敛性",
  "fig_flow": "28 流程图人数",
  "fig_metrics": "29 早期拟合与后期评价",
  "fig_roc_pr": "30 主模型与时序模型曲线",
  "fig_calibration": "31 两模型校准分组",
  "fig_policy": "32 风险阈值与净获益",
  "fig_rank": "33 特征重要性排序",
  "fig_paths": "34 分组贡献路径",
  "fig_swarm": "35 分组特征贡献",
  "fig_waterfall": "36 最高风险十分组瀑布图数据",
  "fig_capacity": "37 复核容量对照",
  "curves": "38 五模型区分度曲线",
  "deciles": "39 五模型风险十分组",
  "nb": "40 五模型决策曲线",
  "s6_late_risk": "41 低中高风险组事件率",
  "ablation36": "42 肾功能变量消融",
  "explain36_dependence": "43 特征依赖关系",
  "paired36": "44 原有配对比较",
  "sensitivity36": "45 原有敏感性和分组验证",
  "update36_groups": "46 原有时间更新和亚组",
  "update36_strategies": "47 不同肌酐复核策略",
  "eligibility36": "48 原有排除规则复查",
  "original36": "49 早期方案的分组验证",
  "s7_restrictions": "50 按随访和缺失限定的后期表现",
  "s7_extra_masks": "51 脓毒症与肾损伤先后关系",
  "s3_compare": "52 模型选择及历史对照",
  "features36": "53 主模型输入变量",
  "relabel36": "54 基线变化后的结局重判",
  "explain36_pairs": "55 特征交互分析",
  "update36_causes": "56 未及时回报的原因",
  "update36_intervals": "57 更新模型的置信区间",
  "s6_late_smooth": "58 后期平滑校准曲线",
  "s6_late_ici": "59 后期整合校准指数",
  "explain36_rank": "60 旧版特征贡献排序复查",
  "s2_ci_full": "61 时序模型内部交叉验证区间",
  "s3_ci_full": "62 候选模型内部交叉验证区间",
  "s3_folds": "63 候选模型各折结果",
  "s2_folds_full": "64 时序模型各折结果",
  "splits36": "65 跨年代及病区分组人数",
  "variants36": "66 变量组合定义",
  "explain36_restrictions": "67 受限人群中的肾功能贡献",
  "update36_thresholds": "68 更新后的复核阈值",
  "clocks36": "69 肌酐各时点核对"
}
FIG={
  "Fig01_Workflow": "图01 研究设计与患者筛选",
  "Fig02_LightGBM_ROC_PR": "图02 主模型区分度",
  "Fig03_LightGBM_Calibration_DCA": "图03 主模型校准与决策曲线",
  "Fig04_LightGBM_SHAP": "图04 主模型特征贡献",
  "Fig05_GRU_ROC_PR": "图05 时序模型区分度",
  "Fig06_GRU_Calibration_DCA": "图06 时序模型校准与决策曲线",
  "Fig07_Review_capacity": "图07 主模型预警负担及复核容量",
  "Fig08_Conformal_Direct": "图08 主模型保形预测",
  "FigS01_Conformal_GRU": "补图01 时序模型保形预测",
  "FigS02_Performance": "补图02 五模型综合评价",
  "FigS03_Strict_refits": "补图03 限制人群重训与配对差异",
  "FigS04_GRU_training": "补图04 时序模型训练及稳定性",
  "FigS05_GRU_heatmaps": "补图05 动态测量覆盖率与逐时贡献",
  "FigS06_GRU_attribution": "补图06 时序模型归因与四模型覆盖率",
  "FigS07_SCr_availability": "补图07 肌酐可见性及校准",
  "FigS08_Renal_and_transport": "补图08 肾功能消融及跨组评价",
  "FigS09_Clinical_sensitivity": "补图09 纳排与结局敏感性分析",
  "FigS10_GRU_review": "补图10 时序模型复核负担与风险分层"
}

from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

# 西文字体缺少的汉字由中文字体补足。
import os
if os.name=='nt':
    for _fn in ('msyh.ttc','msyhbd.ttc','simsun.ttc','simhei.ttf'):
        _p=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/_fn
        if _p.exists():font_manager.fontManager.addfont(str(_p))
FONTS = {f.name for f in font_manager.fontManager.ttflist}
def _font(*names):
    return next((x for x in names if x in FONTS), 'DejaVu Sans')

ZH = _font('Microsoft YaHei','PingFang SC','Source Han Sans SC','Source Han Sans CN',
           'Noto Sans CJK SC','Noto Sans SC','SimHei','SimSun','WenQuanYi Zen Hei','Noto Sans CJK JP')
if ZH=='DejaVu Sans':raise RuntimeError('需要中文字体，请安装微软雅黑或思源黑体。')
ZH_SERIF = _font('SimSun','Songti SC','Noto Serif CJK SC',ZH)
SANS = _font('Arial','Liberation Sans','DejaVu Sans')
NARROW = _font('Arial Narrow', 'Liberation Sans Narrow', SANS)
SERIF = _font('Times New Roman','Liberation Serif','DejaVu Serif')
BLUE,ORANGE = '#4772bd','#ff6932'
RED,AZURE = '#ff0052','#008bfb'
CMAP = LinearSegmentedColormap.from_list('attribution',[AZURE,'#9033c3',RED])
MODEL = {'Direct':'LightGBM','GRU':'衰减 GRU＋肾功能指标'}
LABELS = dict(logratio='肌酐比值对数', Last_l_SCr='前 6 h 末次肌酐',logbase='参考肌酐对数',
              Last_l_AG='阴离子间隙',Last_v_HR='心率',Last_l_lactate='乳酸',
              delta='48 h 肌酐变化量',age='年龄',Last_l_pH='pH',Last_l_TBil='总胆红素',
              Change_l_lactate='乳酸变化量',other='其他特征')

def _read(tables,name):
    return pd.read_csv(tables/(DATA['fig_'+name]+'.csv'))

def _fig(w,h):
    f = Figure(figsize=(w,h),dpi=100)
    FigureCanvasAgg(f)
    return f


from PIL import Image, features as 图像功能
TIFF_DPI = 600

def 保存TIFF(fig, out, stem):
    """以 PNG 的画布尺寸按印刷分辨率导出 TIFF。"""
    target = out / "TIFF"
    target.mkdir(exist_ok=True)
    path = target / (stem + ".tiff")
    dpi, color = fig.dpi, fig.get_facecolor()
    try:
        fig.set_facecolor("white")
        fig.set_dpi(TIFF_DPI)
        rgba, size = fig.canvas.print_to_buffer()
        with Image.frombuffer("RGBA", size, rgba, "raw", "RGBA", 0, 1) as frame:
            with frame.convert("RGB") as rgb:
                rgb.save(path, format="TIFF", compression="tiff_lzw",
                         dpi=(TIFF_DPI, TIFF_DPI))
    finally:
        fig.set_dpi(dpi)
        fig.set_facecolor(color)
    with Image.open(path) as check:
        if (check.format != "TIFF" or check.size != size or check.mode != "RGB"
                or check.tag_v2.get(259) != 5 or check.tag_v2.get(296) != 2
                or any(abs(float(check.tag_v2.get(tag,0))-TIFF_DPI)>0.01 for tag in (282,283))):
            raise IOError("TIFF格式或分辨率不符：" + str(path))

def _save(fig,out,stem):
    stem=FIG[stem]
    fig.savefig(out/(stem+'.png'),dpi=300,facecolor='white')
    fig.savefig(out/(stem+'.pdf'),dpi=300,facecolor='white',metadata={'CreationDate':None})
    保存TIFF(fig, out, stem)
    fig.clear()

def _flow(tables,out):
    r = _read(tables,'flow').iloc[0]
    assert r.known==r.n+r.uncertain and r.known_events==r.events+r.uncertain_e
    assert r.n==r.dev+r.late and r.events==r.dev_events+r.late_events
    assert r.clinical_first==r.unknown_n+r.known
    f=_fig(17.6,8.6)
    a=f.add_axes([0,0,1,1],xlim=(0,1760),ylim=(860,0))
    a.set_axis_off()
    ren=f.canvas.get_renderer()
    def label(x,y,text,fs=16,bold=False,width=999,anchor='center'):
        tt=a.text(x,y,text,ha=anchor,va='center',fontsize=fs,fontfamily=[NARROW,ZH],
                  weight='bold' if bold else 'normal',linespacing=1.03)
        bound=tt.get_window_extent(ren)
        if bound.width>width:
            tt.set_fontsize(fs*width/bound.width*.99)
        return tt
    def box(x,y,w,h,title='',lines='',bg='white',dashed=False,left=False,fs=15):
        a.add_patch(Rectangle((x,y),w,h,ec='black',fc=bg,lw=1.65,ls=(0,(4,2)) if dashed else '-'))
        if not title:return
        align='left' if left else 'center'
        tx=x+11 if left else x+w/2
        t=label(tx,0,title,fs+1.4,True,w-18,align)
        b=label(tx,0,lines,fs,False,w-18,align)
        ht=t.get_window_extent(ren).height
        hb=b.get_window_extent(ren).height
        if ht+hb>h-10:
            for tt in (t,b):tt.set_fontsize(tt.get_fontsize()*(h-11)/(ht+hb))
            ht=t.get_window_extent(ren).height
            hb=b.get_window_extent(ren).height
        t.set_y(y+(h-hb-3)/2)
        b.set_y(y+(h+ht+3)/2)
    def arrow(x,y,u,v):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=17,
                                    lw=1.9,color='black',shrinkA=0,shrinkB=1))
    def line(*points):
        a.plot(*zip(*points),c='black',lw=1.85)
    def fork(x,y,mid,left,right,dest):
        line((x,y),(x,mid))
        line((left,mid),(right,mid))
        for xx in [left,right]:arrow(xx,mid,xx,dest)
    a.plot([635,635],[10,846],c='black',lw=1.4)
    label(14,31,'A   研究队列筛选流程',23,True,590,'left')
    label(656,31,'B   模型开发与时间验证流程',23,True,1080,'left')
    gray='#f2f2f2'
    # 取每名患者首次符合条件的记录之前按入住次数统计。
    clinical=pd.read_csv(tables/(DATA['clinical_flow']+'.csv')).set_index('rule')
    assert (clinical.incoming-clinical.excluded==clinical.remaining).all()
    assert clinical.at['paired_AVE','remaining']==r.paired
    assert clinical.at['organ_time','remaining']==r.organ_timing
    assert clinical.at['observed','remaining']==r.known
    assert clinical.at['dated','remaining']==r.n
    box(16,65,598,108,f"全部 ICU 入住记录（{clinical.at['age','incoming']:,} 次）",
        f"年龄 18～89 岁（{clinical.at['age','remaining']:,} 次）\n入 ICU 后 6 h 存活且仍在 ICU（{clinical.at['alive_icu','remaining']:,} 次）\n"
        f'6 h 内培养与抗菌药物记录配对符合要求（{r.paired:,} 次）')
    arrow(315,173,315,204)
    box(30,204,570,66,'符合器官功能障碍及时序要求',
        f"{clinical.at['organ_time','unique_people']:,} 人，{r.organ_timing:,} 次入住")
    arrow(315,270,315,300)
    box(56,300,518,175,f'依次排除（共 {r.organ_timing-r.after_severe:,} 次）',
        f'终末期肾病或既往透析（{r.organ_timing-r.after_esrd:,} 次）\n截至第 6 小时已接受肾脏替代治疗（{r.after_esrd-r.after_krt:,} 次）\n'
        f'缺少参考肌酐（{r.after_krt-r.after_ref:,} 次）\n索引时点前已有急性肾损伤（{r.after_ref-r.after_prior:,} 次）\n'
        f'截至第 6 小时已有重度急性肾损伤（{r.after_prior-r.after_severe:,} 次）')
    arrow(315,475,315,505)
    box(37,505,556,102,f'符合条件的 ICU 入住记录（{r.after_severe:,} 次）',
        f'每人保留首次符合条件的入住（{r.clinical_first:,} 人）\n排除结局不明者（{r.unknown_n:,} 人）')
    arrow(315,607,315,637)
    box(15,637,600,78,f'内部验证（{r.known:,} 人，{r.known_events:,} 例事件）',
        f'{r.uncertain:,} 人年代未定，未纳入时间验证')
    fork(315,715,744,158,473,765)
    box(14,765,288,78,'早期队列',f'{r.dev:,} 人，{r.dev_events:,} 例事件')
    box(329,765,288,78,'后期队列',f'{r.late:,} 人，{r.late_events:,} 例事件')
    # 时间验证为回顾性评价，后期队列的结果此前已查看。
    box(664,71,536,158,'B1. 预测任务与时间窗',
        'MIMIC-IV 3.1 和 MIMIC-IV-ED 2.2\n入 ICU 后前 6 h 的资料及既往病史\n'
        '入 ICU 后超过 6 h 至 24 h 内首次记录到\n院内重度急性肾损伤（肌酐或肾脏替代治疗判据）',gray,left=True)
    arrow(1200,150,1270,150)
    box(1270,71,460,158,'B2. 推断入院年代',
        f'纳入时间验证 {r.n:,} 人\n早期组的年代区间上限早于 2017 年\n'
        '后期组的年代区间下限为 2017 年或以后\n同中心回顾性评价',gray,left=True)
    arrow(1500,229,1500,264)
    box(664,264,1066,212,bg='#ededed',dashed=True)
    label(678,293,'B3. 各训练集内的建模流程',18,True,418,'left')
    label(1711,293,'预处理及校准参数均在训练集中估计',13,False,580,'right')
    steps=[(679,165,'输入变量','既往病史\n及早期\n测量结果'),
           (881,169,'数据预处理','按模型要求\n插补缺失值\n并调整尺度'),
           (1087,181,'预测模型','LightGBM、\nGRU 及\n对照模型'),
           (1305,175,'内部交叉验证','使用折外\n预测结果\n进行校准'),
           (1517,195,'重新拟合','使用完整\n训练集拟合\n基础模型')]
    for i,(x,w,h,l) in enumerate(steps):
        box(x,331,w,122,h,l,fs=14.5)
        if i:arrow(steps[i-1][0]+steps[i-1][1],392,x,392)
    line((1614,453),(1614,508),(772,508))
    arrow(772,508,772,545)
    box(664,545,216,251,'B4. 预测','对留出数据\n应用已确定的\n预处理方法\n和预测模型',gray)
    arrow(880,666,932,666)
    box(932,545,389,298,bg=gray)
    label(1127,570,'B5. 模型性能评价',16.5,True,365)
    box(945,595,363,107,'内部交叉验证',
        '五折交叉验证，重复 3 次\n评价区分度与校准度',fs=14)
    box(945,716,363,113,'时间验证',
        '评价后期队列的模型表现\n净获益及预警负担',fs=14)
    line((1321,666),(1352,666));line((1352,610),(1352,773))
    arrow(1352,610,1384,610);arrow(1352,773,1384,773)
    box(1384,545,346,131,'B6. 模型解释','LightGBM 的 SHAP 分析\nGRU 的时序归因分析',gray,fs=14)
    box(1384,709,346,134,'仅供研究使用','此前已查看后期队列结果\n尚未进行前瞻性临床评价',gray,fs=14)
    _save(f,out,'Fig01_Workflow')

def _panels(gru=False,policy=False):
    f=_fig(12,9.3 if policy else 9.9)
    axes=f.subplots(2,2)
    f.subplots_adjust(left=.088,right=.975,bottom=.08,top=.926,wspace=.233,hspace=.35 if policy else .44)
    for i,a in enumerate(axes.flat):
        a.set_axisbelow(True)
        a.grid(True,color='#ededed' if policy or gru else '#cfcfcf',lw=.8)
        for sp in a.spines.values():
            sp.set_visible(not gru)
            sp.set_color('#777777' if policy else '#c4c4c4')
        a.tick_params(length=3 if policy else 0,pad=5)
        a.text(-.115 if policy else .015,1.06 if policy else 1.154,'ABCD'[i],
               transform=a.transAxes,ha='left',va='center',fontfamily=SANS if policy else SERIF,
               fontsize=19 if policy else 16,fontweight='bold')
    return f,axes

def _performance(tables,out,model):
    roc=_read(tables,'roc_pr')
    metrics=_read(tables,'metrics')
    bins=_read(tables,'calibration')
    policy=_read(tables,'policy')
    title=MODEL[model]
    gru=model=='GRU'
    f,ax=_panels(gru)
    g,bx=_panels(gru)
    ticks=np.linspace(0,1,6)
    for j,split in enumerate(['fit','late']):
        def sub(df):
            return df[(df['sample']==split)&(df.model==model)]
        m=sub(metrics).iloc[0]
        roc1=sub(roc)
        cal=sub(bins)
        pol=sub(policy)
        assert cal.n.sum()==roc1.rank_n.iloc[-1]==m.n
        assert np.isclose(cal.n@cal.observed,m.events)
        assert (pol.tp+pol.fn==m.events).all() and (pol.tn+pol.fp==m.n-m.events).all()
        sample=['训练集拟合','时间验证'][j]
        a=ax[0,j]
        a.plot(np.r_[0,roc1.fpr],np.r_[0,roc1.recall],color=BLUE,lw=1.7,label=f'ROC 曲线（AUROC = {m.auc:.3f}）')
        a.plot([0,1],[0,1],'--',c='black' if j else '#0000ac',lw=1.35)
        a.set(xlabel='假阳性率',ylabel='真阳性率',xticks=ticks,yticks=ticks,
              xlim=(-.02,1.01),ylim=(-.02,1.02))
        a.set_title(f'{title} 的 ROC 曲线（{sample}）')
        a.legend(loc='lower right',frameon=False)
        a=ax[1,j]
        x=roc1.recall.to_numpy()
        v=roc1.precision.to_numpy()
        a.fill_between(x,0,v,color='#a0eea0',alpha=.61)
        a.plot(x,v,color='black',lw=1.55,label='精确率与召回率曲线')
        a.axhline(m.ap,color='#fc8598',ls='--',lw=1.4,label=f'平均精确率 = {m.ap:.3f}')
        a.axhline(m.rate,color='#555555',ls=':',lw=1.45,label=f'事件率 = {m.rate:.3f}')
        a.set(xlabel='召回率',ylabel='精确率',xticks=ticks,yticks=ticks,xlim=(0,1),ylim=(0,1.008))
        a.set_title(f'{title} 的 PR 曲线（{sample}）')
        a.legend(loc='upper right',frameon=False)
        a=bx[0,j]
        a.plot(cal.predicted,cal.observed,color=BLUE,marker='o',ms=4.8,lw=1.4,label=title)
        a.plot([0,1],[0,1],ls='--',color=ORANGE,lw=1.15,label='理想校准')
        a.set(xlabel='预测概率',ylabel='实际事件率',xticks=ticks,yticks=ticks,
              xlim=(-.022,1.03),ylim=(-.027,1.03))
        a.set_title(f'{title} 的校准曲线（{sample}）')
        a.legend(loc='upper left',frameon=False)
        a=bx[1,j]
        a.plot(pol.threshold,pol.nb,c=BLUE,lw=1.65,label=title)
        a.plot(pol.threshold,pol.all_nb,':',c=ORANGE,lw=1.55,label='全部复核')
        a.axhline(0,c='#209358',ls='-.',lw=1.3,label='均不复核')
        a.axhline(m.rate,c='#ec3333',ls='--',lw=1.3,label='理论上限')
        a.set_title(f'决策曲线（{sample}）')
        a.set(xlabel='阈值概率',ylabel='净获益',xlim=(.005,.305),ylim=(-.011,.139),
              xticks=[.01,.05,.10,.15,.20,.25,.30],yticks=np.arange(0,.121,.02))
        a.legend(loc='upper right',frameon=False,ncol=2,fontsize=9.3,columnspacing=1.1)
    _save(f,out,'Fig05_GRU_ROC_PR' if gru else 'Fig02_LightGBM_ROC_PR')
    _save(g,out,'Fig06_GRU_Calibration_DCA' if gru else 'Fig03_LightGBM_Calibration_DCA')

def _shap(tables,out):
    rank=_read(tables,'rank')
    cloud=_read(tables,'swarm')
    paths=_read(tables,'paths')
    waterfall=_read(tables,'waterfall')
    f=_fig(14.25,10.4)
    axes=f.subplots(2,2)
    f.subplots_adjust(left=.145,right=.974,bottom=.081,top=.898,hspace=.47,wspace=.48)
    for i,a in enumerate(axes.flat):
        a.set_axisbelow(True)
        a.grid(True,color='#d2d2d2',lw=.83)
        for sp in ['top','left','right']:a.spines[sp].set_visible(False)
        a.spines['bottom'].set_color('#c7c7c7')
        a.tick_params(axis='y',length=0,pad=9)
        a.text(-.031,1.185 if i<2 else 1.135,'ABCD'[i],transform=a.transAxes,
               fontsize=16,fontweight='bold',fontfamily=SERIF)
    a=axes[0,0]
    a.axvline(0,c='#888888',lw=1)
    for i,nm in enumerate(rank.name):
        data=cloud[cloud.name==nm]
        assert data.n.sum()==paths.n.sum() and data.n.min()>=12
        x=data.contribution.to_numpy()
        colors=data.color.to_numpy()
        # 在相邻的 SHAP 值区间内沿纵向错开各点。
        bins=np.rint(x/.046)
        z=np.zeros(len(x))
        for k in np.unique(bins):
            g=np.flatnonzero(bins==k)
            size=len(g)
            offsets=(np.arange(size)-(size-1)/2)*min(.089,.76/size)
            z[g]=offsets[np.argsort((np.arange(size)*.618033989)%1)]
        rgba=CMAP(np.clip(colors,0,1))
        rgba[colors<0]=mpl.colors.to_rgba('#a6a6a6')
        a.scatter(x,9-i+z,s=9,c=rgba,edgecolors='none',alpha=.91)
    a.set_yticks(np.arange(10),[LABELS[n] for n in rank.name[::-1]])
    a.set(ylim=(-.65,9.65),xlabel='组均 SHAP 值（对数优势）')
    a.set_position([.145,a.get_position().y0,.273,a.get_position().height])
    ca=f.add_axes([.431,a.get_position().y0,.005,a.get_position().height])
    cb=f.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1),cmap=CMAP),cax=ca)
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
    cb.set_ticks([0,1],labels=['低','高'])
    cb.set_label('特征值',labelpad=-1)
    cb.ax.tick_params(length=0,labelsize=10)
    cb.outline.set_visible(False)
    a=axes[0,1]
    cols=list(paths.columns[2:])
    for j,path in enumerate(paths[cols].to_numpy()):
        a.plot(path,np.arange(len(path)),c=CMAP(j/(len(paths)-1)),alpha=.88,lw=.95)
    a.set_yticks(np.arange(1,len(cols)),['其余 42 项特征' if k=='other' else LABELS[k] for k in cols[1:]])
    a.set(ylim=(-.09,len(cols)-.48),xlabel='各风险组平均模型输出（对数优势）')
    a.tick_params(axis='x',top=True,labeltop=True,pad=5)
    # 色带由低到高表示预测风险。
    pos=a.get_position()
    strip=f.add_axes([pos.x0,pos.y1-.006,pos.width,.006])
    strip.pcolormesh(np.linspace(0,1,150)[None,:],cmap=CMAP,shading='auto',edgecolors='face')
    strip.set_axis_off()
    a=axes[1,0]
    xpos=rank.value.to_numpy()[::-1]
    a.barh(np.arange(10),xpos,height=.68,color=RED)
    a.set_yticks(np.arange(10),[LABELS[n] for n in rank.name[::-1]])
    a.set(xlim=(0,xpos.max()*1.17),ylim=(-.65,9.65),xlabel='平均绝对 SHAP 值（对数优势）')
    for i,v in enumerate(xpos):a.text(v+.007,i,f'{v:.3f}',c=RED,va='center',fontsize=10)
    a=axes[1,1]
    start=waterfall.value.iloc[0]
    stop=waterfall.value.iloc[-1]
    features=waterfall[waterfall.step=='feature'].iloc[::-1]
    assert np.isclose(start+features.value.sum(),stop)
    a.set_title('LightGBM 的 SHAP 瀑布图（最高风险十分组）',pad=33,fontsize=12)
    a.set_yticks(np.arange(len(features)),['其余 43 项特征' if k=='other' else LABELS[k] for k in features.name])
    a.set(xlim=(start-.14,stop+.42),ylim=(-.78,len(features)-.23),xlabel='模型输出（对数优势）')
    current=start
    for i,v in enumerate(features.value):
        dest=current+v
        sign=1 if v>=0 else -1
        shaft=dest-sign*min(.052,.57*abs(v))
        color=RED if v>=0 else AZURE
        a.add_patch(Polygon([(current,i-.36),(shaft,i-.36),(dest,i),(shaft,i+.36),(current,i+.36)],
                            closed=True,fc=color,ec=color,lw=.4,zorder=3))
        if i<len(features)-1:a.plot([dest,dest],[i+.36,i+.64],color='#777777',ls=':',lw=.9)
        large=abs(v)>.49
        a.text((dest+current)/2 if large else dest+.045*sign,i,f'{v:+.2f}',va='center',
               ha='center' if large else ('left' if sign==1 else 'right'),color='white' if large else color,fontsize=10,zorder=4)
        current=dest
    a.text(start,-.60,f'基准值 = {start:.3f}',va='center',ha='left',fontsize=9.5,color='#555555')
    a.text(.996,1.03,f'组均值 = {stop:.3f}',va='bottom',ha='right',transform=a.transAxes,fontsize=10)
    for a in axes.flat:
        for t in a.get_yticklabels():t.set_fontfamily([SERIF,ZH_SERIF])
    _save(f,out,'Fig04_LightGBM_SHAP')

def _alerts(tables,out):
    p=_read(tables,'policy')
    p=p[(p['sample']=='late')&(p.model=='Direct')]
    cap=_read(tables,'capacity')
    if (tables/(DATA['cap']+'.csv')).is_file():
        add=pd.read_csv(tables/(DATA['cap']+'.csv'))
        overlap=add.merge(cap,on=['frac','model'],validate='1:1')
        assert len(overlap)==len(cap)
        for key in ('review','tp','capture'):
            np.testing.assert_allclose(overlap[key+'_x'],overlap[key+'_y'])
        cap=pd.concat([cap,add[add.model.isin(['Ridge','RCS'])]],ignore_index=True)
    f,ax=_panels(policy=True)
    a,b,c,d=ax.flat
    x=p.threshold
    a.plot(x,p.sens,label='灵敏度',lw=1.95)
    a.plot(x,p.ppv,label='阳性预测值',lw=1.95)
    a.set(ylabel='比例',ylim=(-.04,1.06))
    b.plot(x,p.alerts100,label='每百人预警人数',lw=1.95)
    b.plot(x,p.false100,label='每百人误报人数',lw=1.95)
    b.set(ylabel='每 100 人中的预警人数')
    c.plot(x,p.nne,lw=1.95)
    c.set(ylabel='检出 1 例事件所需复核人数')
    for panel in (a,b,c):
        panel.set(xticks=[.01,.05,.1,.15,.2,.25,.3],xlabel='风险阈值')
    models={'Direct':'LightGBM','Simple':'简式岭回归','GRU':'衰减 GRU＋肾功能指标',
            'Ridge':'同输入岭回归','RCS':'样条岭回归'}
    for j,(k,label) in enumerate(models.items()):
        sub=cap[cap.model==k].sort_values('frac')
        if len(sub):
            assert len(sub)==6
            d.plot(sub.frac*100,sub.capture,label=label,marker=['o','s','^','D','v'][j],ms=5,lw=1.65,
                   ls=['-','--','-.',':','--'][j],markerfacecolor='white' if j>2 else None,zorder=7-j)
    d.set(ylabel='事件捕获率',xlabel='每百人中可复核人数',
          xticks=[5,10,20,30,40,50],ylim=(.18,1.02))
    titles=['不同阈值下 LightGBM 的灵敏度和阳性预测值','不同阈值下 LightGBM 的预警负担',
            '各阈值下 LightGBM 检出 1 例所需复核人数','固定复核容量下的事件捕获率']
    for j,panel in enumerate(ax.flat):
        panel.set_title(f"图 7{'ABCD'[j]}. "+titles[j],fontsize=11.7,pad=10)
        if j!=2:
            panel.legend(loc=['lower right','upper right',None,'lower right'][j],fontsize=9.6,framealpha=1,
                         fancybox=False,borderpad=.7,handlelength=2)
    _save(f,out,'Fig07_Review_capacity')

def draw_original(tables,out):
    """生成前七张主图的 PNG、内嵌字体的 PDF 和 TIFF。"""
    tables=Path(tables)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    # 恢复默认样式，避免使用者的配置改变图形。
    style={k:v for k,v in mpl.rcParamsDefault.items() if k!='backend'}
    style.update({'font.family':[SANS,ZH],'pdf.fonttype':42,'ps.fonttype':42,'font.size':11.2,
                  'axes.titlesize':12.2,'axes.labelsize':11.8,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
                  'legend.fontsize':10.5,'axes.unicode_minus':True})
    with mpl.rc_context(style):
        _flow(tables,out)
        _performance(tables,out,'Direct')
        _shap(tables,out)
        _performance(tables,out,'GRU')
        _alerts(tables,out)


"""图 8 与补图。读取研究汇总数据。"""
from pathlib import Path
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import pandas as pd
import numpy as np

C=['#1f77b4','#ff7f0e','#2ca02c','#9467bd','#555555']
M={'Direct':'LightGBM','GRU':'衰减 GRU＋肾功能','RCS':'样条岭回归','Ridge':'岭回归','Simple':'简式岭回归'}
def panel(no,titles,wide=12.0,ht=8.0):
    fig=Figure(figsize=(wide,ht),layout='constrained')
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(w_pad=.13,h_pad=.15,hspace=.04,wspace=.04)
    axes=fig.subplots(len(titles)//2,2).ravel()
    for ax,l,t in zip(axes,'ABCD',titles):
        ax.set_title(f'图 {no}{l}. {t}',pad=10)
        ax.set_axisbelow(True)
        ax.grid(color='#e8e8e8',lw=.6)
        ax.text(-.105,1.045,l,transform=ax.transAxes,fontsize=18,weight='bold',va='bottom')
        for e in ax.spines.values():e.set_color('#777777')
    return fig,axes
# 依次记录坐标区左边距、下边距、宽和高占画布的比例。
# PNG 和 PDF 各用一组固定坐标，避免标签宽度影响布局。
原图位置 = {
    '图08 主模型保形预测': {
        '.png': [[0.056184948145814, 0.572269422743056, 0.431901902780753, 0.363302977157053], [0.557264763885914, 0.572269422743056, 0.431901902780753, 0.363302977157053], [0.056184948145814, 0.072186516655816, 0.431901902780753, 0.363302977157053], [0.557264763885914, 0.072186516655816, 0.431901902780753, 0.363302977157053]],
        '.pdf': [[0.056167492303076, 0.572066752115885, 0.431761665361049, 0.363498030345963], [0.557405001305618, 0.572066752115885, 0.431761665361049, 0.363498030345963], [0.056167492303076, 0.072062513563368, 0.431761665361049, 0.363498030345963], [0.557405001305618, 0.072062513563368, 0.431761665361049, 0.363498030345963]],
    },
    '补图01 时序模型保形预测': {
        '.png': [[0.056184948145814, 0.572269422743056, 0.431901902780753, 0.363302977157053], [0.557264763885914, 0.572269422743056, 0.431901902780753, 0.363302977157053], [0.056184948145814, 0.072186516655816, 0.431901902780753, 0.363302977157053], [0.557264763885914, 0.072186516655816, 0.431901902780753, 0.363302977157053]],
        '.pdf': [[0.056167492303076, 0.572066752115885, 0.431761665361049, 0.363498030345963], [0.557405001305618, 0.572066752115885, 0.431761665361049, 0.363498030345963], [0.056167492303076, 0.072062513563368, 0.431761665361049, 0.363498030345963], [0.557405001305618, 0.072062513563368, 0.431761665361049, 0.363498030345963]],
    },
    '补图02 五模型综合评价': {
        '.png': [[0.056184465802064, 0.572269422743056, 0.431902143952628, 0.363302977157053], [0.557264522714039, 0.572269422743056, 0.431902143952628, 0.363302977157053], [0.056184465802064, 0.072186516655816, 0.431902143952628, 0.363302977157053], [0.557264522714039, 0.072186516655816, 0.431902143952628, 0.363302977157053]],
        '.pdf': [[0.056167490973616, 0.572066752115885, 0.431761666025779, 0.363498030345963], [0.557405000640888, 0.572066752115885, 0.431761666025779, 0.363498030345963], [0.056167490973616, 0.072062513563368, 0.431761666025779, 0.363498030345963], [0.557405000640888, 0.072062513563368, 0.431761666025779, 0.363498030345963]],
    },
    '补图03 限制人群重训与配对差异': {
        '.png': [[0.065566801848235, 0.548155331081814, 0.420266531485099, 0.3863793741138], [0.568900135181568, 0.548155331081814, 0.420266531485098, 0.3863793741138], [0.065566801848235, 0.048072424994575, 0.420266531485099, 0.386379374113799], [0.568900135181568, 0.048072424994575, 0.420266531485098, 0.386379374113799]],
        '.pdf': [[0.065745476616753, 0.548014662000868, 0.420046313250507, 0.386514506109642], [0.569120353416161, 0.548014662000868, 0.420046313250506, 0.386514506109642], [0.065745476616753, 0.048010423448351, 0.420046313250507, 0.386514506109642], [0.569120353416161, 0.048010423448351, 0.420046313250506, 0.386514506109642]],
    },
    '补图04 时序模型训练及稳定性': {
        '.png': [[0.065011246292679, 0.582188403670358, 0.407471228705512, 0.353811241164184], [0.581695437961155, 0.582188403670358, 0.407471228705512, 0.353811241164184], [0.065011246292679, 0.092024478510421, 0.407471228705512, 0.353811241164184], [0.581695437961155, 0.092024478510421, 0.407471228705512, 0.353811241164184]],
        '.pdf': [[0.06541995578342, 0.582158134700688, 0.407121836344401, 0.353841539212091], [0.582044830322266, 0.582158134700688, 0.407121836344401, 0.353841539212091], [0.06541995578342, 0.092245278732972, 0.407121836344401, 0.353841539212091], [0.582044830322266, 0.092245278732972, 0.407121836344401, 0.353841539212091]],
    },
    '补图05 动态测量覆盖率与逐时贡献': {
        '.png': [[0.062476459510358, 0.059535271468714, 0.350355569168397, 0.862020562173305], [0.557391713747646, 0.059535271468714, 0.350355569168396, 0.862020562173305], [0.42684625144549, 0.27744268058696, 0.01751777845842, 0.426205743936813], [0.921761505682778, 0.277442680586962, 0.01751777845842, 0.42620574393681]],
        '.pdf': [[0.062548552259887, 0.059433000877005, 0.350082643576221, 0.862119933605308], [0.557389874646892, 0.059433000877005, 0.350082643576221, 0.862119933605308], [0.426634501579156, 0.277556101999277, 0.017504132178811, 0.425873731360762], [0.921475823966162, 0.277556101999277, 0.017504132178811, 0.425873731360762]],
    },
    '补图06 时序模型归因与四模型覆盖率': {
        '.png': [[0.056184058777094, 0.572269422743056, 0.431902347465113, 0.363302977157053], [0.557264319201553, 0.572269422743056, 0.431902347465113, 0.363302977157053], [0.056184058777094, 0.072186516655816, 0.431902347465113, 0.363302977157053], [0.557264319201553, 0.072186516655816, 0.431902347465113, 0.363302977157053]],
        '.pdf': [[0.056167489851754, 0.572066752115885, 0.43176166658671, 0.363498030345963], [0.557405000079957, 0.572066752115885, 0.43176166658671, 0.363498030345963], [0.056167489851754, 0.072062513563368, 0.43176166658671, 0.363498030345963], [0.557405000079957, 0.072062513563368, 0.43176166658671, 0.363498030345963]],
    },
    '补图07 肌酐可见性及校准': {
        '.png': [[0.056183983458314, 0.559472749498155, 0.431902385124503, 0.375548950163029], [0.557264281542164, 0.559472749498155, 0.431902385124503, 0.375548950163029], [0.056183983458314, 0.048072424994575, 0.431902385124503, 0.375548950163029], [0.557264281542164, 0.048072424994575, 0.431902385124503, 0.375548950163029]],
        '.pdf': [[0.056167489644156, 0.559301079644097, 0.431761666690509, 0.375714045651858], [0.557404999976158, 0.559301079644097, 0.431761666690509, 0.375714045651858], [0.056167489644156, 0.048010423448351, 0.431761666690509, 0.375714045651858], [0.557404999976158, 0.048010423448351, 0.431761666690509, 0.375714045651858]],
    },
    '补图08 肾功能消融及跨组评价': {
        '.png': [[0.104044444444444, 0.569657274933066, 0.38569445130817, 0.367465581815909], [0.596450006863725, 0.569657274933066, 0.38569445130817, 0.367465581815909], [0.104044444444444, 0.069577365451389, 0.38569445130817, 0.367465581815909], [0.596450006863725, 0.069577365451389, 0.38569445130817, 0.367465581815909]],
        '.pdf': [[0.104479861111111, 0.569481947974188, 0.385231451334076, 0.367634486488204], [0.596796034667409, 0.569481947974188, 0.385231451334076, 0.367634486488204], [0.104479861111111, 0.069477862622364, 0.385231451334076, 0.367634486488204], [0.596796034667409, 0.069477862622364, 0.385231451334076, 0.367634486488204]],
    },
    '补图09 纳排与结局敏感性分析': {
        '.png': [[0.096793134598013, 0.557345120868986, 0.414011798826712, 0.379775804067965], [0.575419095482231, 0.557345120868986, 0.414011798826712, 0.379775804067965], [0.096793134598013, 0.045783261899595, 0.414011798826712, 0.379775804067965], [0.575419095482231, 0.045783261899595, 0.414011798826712, 0.379775804067965]],
        '.pdf': [[0.096915932700994, 0.557181625769883, 0.413955855440006, 0.379933060143372], [0.575475038868937, 0.557181625769883, 0.413955855440006, 0.379933060143372], [0.096915932700994, 0.045724212807953, 0.413955855440006, 0.379933060143372], [0.575475038868937, 0.045724212807953, 0.413955855440006, 0.379933060143372]],
    },
    '补图10 时序模型复核负担与风险分层': {
        '.png': [[0.056292764064344, 0.572269422743056, 0.432873902602323, 0.363302977157053], [0.556292764064344, 0.572269422743056, 0.432873902602323, 0.363302977157053], [0.056292764064344, 0.072186516655816, 0.432873902602323, 0.363302977157053], [0.556292764064344, 0.072186516655816, 0.432873902602323, 0.363302977157053]],
        '.pdf': [[0.056285898557143, 0.572066752115885, 0.432880768109524, 0.363498030345963], [0.556285898557143, 0.572066752115885, 0.432880768109524, 0.363498030345963], [0.056285898557143, 0.072062513563368, 0.432880768109524, 0.363498030345963], [0.556285898557143, 0.072062513563368, 0.432880768109524, 0.363498030345963]],
    },

}
def 原图排版(f,stem,格式):
    位置=原图位置[stem][格式]
    if len(f.axes)!=len(位置):raise ValueError('坐标区数量与原图不符')
    f.set_layout_engine('none')
    for ax,area in zip(f.axes,位置):
        ax.set_axes_locator(None)
        ax.set_position(area)

def finish(f,out,stem):
    stem=FIG[stem]
    原图排版(f,stem,'.png')
    f.canvas.draw()
    for ax in f.axes:
        for txt in [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.texts]:
            if not txt.get_visible() or not txt.get_text():continue
            b=txt.get_window_extent(f.canvas.get_renderer())
            if b.x0< -1 or b.y0< -1 or b.x1>f.bbox.width+1 or b.y1>f.bbox.height+1:raise ValueError((stem,txt.get_text(),'outside page'))
    f.savefig(out/(stem+'.png'),dpi=300,facecolor='white')
    原图排版(f,stem,'.pdf')
    f.savefig(out/(stem+'.pdf'),dpi=300,facecolor='white',metadata={'CreationDate':None})
    原图排版(f,stem,'.png')
    保存TIFF(f, out, stem)
    f.clear()
def key(a,**kw):a.legend(framealpha=.91,fancybox=False,edgecolor='#cccccc',**kw)
def line(a,x,y,t,i,marker='o',**kw):
    a.plot(x,y,label=t,c=C[i],lw=1.55,marker=marker,ms=4,**kw)
def barsets(a,labels,series,yl,loc='best'):
    n=len(series);w=.78/n;xx=np.arange(len(labels))
    for i,(name,y) in enumerate(series):a.bar(xx+w*(i-(n-1)*.5),y,w,color=C[i],label=name)
    a.set_xticks(xx,labels);a.set_ylabel(yl)
    if n>1:
        a.set_ylim(top=a.get_ylim()[1]*1.22)
        key(a,ncol=min(n,3),loc=loc)
def cpfig(r,out,m,no):
    z=r('conformal').query('model==@m')
    x=r('set_sizes').query("model==@m and nominal==0.90").set_index('category')
    assert x.n.sum()==3069 and x.loc['empty','n']==0
    tag='LightGBM' if m=='Direct' else 'GRU＋肾功能'
    f,(a,b,c,d)=panel(no,[tag+' 的预测集构成（名义覆盖率 90%）','后期队列的经验覆盖率','名义覆盖率为 90% 时的实际事件率','预测集大小与名义覆盖率'])
    u=x.loc[['negative','double','positive']]
    for ax,k,lab in [(a,'share','患者比例（%）'),(c,'risk','实际事件率（%）')]:
        ax.bar(range(3),u[k]*100,color=C[0],width=.72)
        ax.set_xticks(range(3),['仅阴性','双元素集','仅阳性'],rotation=12)
        ax.set_ylabel(lab)
    b.plot([.75,.95],[.75,.95],'--',color='#da3232',label='理想覆盖率')
    for i,(k,v) in enumerate(zip(['overall','negative','positive'],['总体','无事件','发生事件'])):line(b,z.nominal,z[k],v,i)
    for i,(k,v) in enumerate(zip(['single','double','empty'],['单元素集','双元素集','空集'])):line(d,z.nominal,z[k]*100,v,i)
    for ax,lab in [(b,'经验覆盖率'),(d,'患者比例（%）')]:
        ax.set_xticks(np.arange(.75,.951,.05));ax.set(xlabel='名义覆盖率',ylabel=lab);key(ax)
    finish(f,out,('Fig08' if m=='Direct' else 'FigS01')+'_Conformal_'+m)
def compare(r,out):
    f,(a,b,c,d)=panel('S2',['后期队列的 ROC 曲线','精确率与召回率曲线','按预测风险十分组校准','后期队列的决策曲线'])
    z=r('performance').query("group=='main'").set_index('model')
    a.plot([0,1],[0,1],'--',color='#aaa');b.axhline(z.loc['Direct','observed'],ls='--',color='#888',label='事件率')
    for i,(m,n) in enumerate(M.items()):
        q=r('curves').query('model==@m');u=r('deciles').query('model==@m');v=r('nb').query('model==@m')
        line(a,q.fpr,q.tpr,f"{n} ({z.loc[m,'auc']:.3f})",i,None)
        line(b,q.tpr,q.ppv,f"{n} ({z.loc[m,'ap']:.3f})",i,None)
        line(c,u.pred,u.obs,n,i)
        line(d,v.threshold,v.net,n,i,None)
    c.plot([0,.5],[0,.5],'--',color='#888')
    d.plot(v.threshold,v['all'],'k--',lw=1,label='全部复核')
    d.axhline(0,c='#888',ls=':',label='均不复核')
    for ax,lx,ly,where in [(a,'1 − 特异度','灵敏度','lower right'),(b,'召回率','精确率','upper right'),(c,'平均预测概率','实际事件比例','upper left'),(d,'风险阈值','净获益','upper right')]:
        ax.set(xlabel=lx,ylabel=ly)
        if ax==d:ax.set_ylim(-.01,.135);key(ax,ncol=2,loc=where,fontsize=8)
        else:key(ax,loc=where)
    finish(f,out,'FigS02_Performance')
def strict(r,out):
    f,axes=panel('S3',['重新拟合后的区分度','重新拟合后的平均精确率','配对 AUROC 差值','配对 Brier 评分差值'],12,8)
    z=r('intervals').set_index(['model','metric','group'])
    for i,(axis,metric) in enumerate(zip(axes,['auc','ap','auc','brier'])):
        models=['Direct','GRU','RCS','Ridge'] if i<2 else ['Direct-GRU','Direct-RCS','Direct-Ridge']
        xx=np.arange(4)
        for j,m in enumerate(models):
            g=z.loc[[(m,metric,k) for k in ['main','H','H0','V0']]]
            name=' – '.join(M[s] for s in m.split('-'))
            axis.errorbar(xx+(j-(len(models)-1)/2)*.135,g.value,yerr=[g.value-g.lo,g.hi-g.value],capsize=2,fmt='o',ms=4,c=C[j],label=name)
        if i>=2:axis.axhline(0,ls='--',c='#777',lw=.9)
        axis.set_xticks(xx,['主分析','H','H0','V0'])
        lo,hi=axis.get_ylim();axis.set_ylim(lo-(hi-lo)*.34,hi)
        axis.set_ylabel(['AUROC（95% 置信区间）','平均精确率（95% 置信区间）','AUROC 差值（95% 置信区间）','Brier 评分差值（95% 置信区间）'][i]);key(axis,loc='lower center',ncol=2 if i<2 else 1,fontsize=8)
    finish(f,out,'FigS03_Strict_refits')
# 两幅热图和横条图按汇总表中的指标代码对齐。
变量名={'v_HR':'心率','v_SBP':'收缩压','v_DBP':'舒张压','v_MAP':'平均动脉压','v_RR':'呼吸频率',
      'v_SpO2':'血氧饱和度','v_Temp':'体温','l_WBC':'白细胞','l_RBC':'红细胞','l_PLT':'血小板',
      'l_Hb':'血红蛋白','l_RDW':'红细胞分布宽度','l_AG':'阴离子间隙','l_lactate':'乳酸','l_SCr':'血肌酐',
      'l_PT':'凝血酶原时间','l_PTT':'部分凝血活酶时间','l_INR':'国际标准化比值','l_albumin':'白蛋白',
      'l_BUN':'尿素氮','l_K':'血钾','l_Na':'血钠','l_TBil':'总胆红素','l_HCO3':'碳酸氢根','l_glucose':'血糖',
      'l_Cl':'血氯','l_pH':'pH','l_pCO2':'二氧化碳分压','l_Hct':'红细胞压积'}
长名称={'l_RDW':'红细胞\n分布宽度','l_PT':'凝血酶原\n时间','l_PTT':'部分凝血\n活酶时间',
        'l_INR':'国际标准化\n比值','l_pCO2':'二氧化碳\n分压'}
def gru(r,out):
    f,(a,b,c,d)=panel('S4',['GRU 训练与内部验证的损失','GRU 训练与内部验证的 AUROC','不同随机种子下的后期 AUROC','GRU 与时序对照模型的比较'])
    v=r('netplus_curve')
    for ax,col,lab in [(a,'loss','二元交叉熵损失'),(b,'auc','AUROC')]:
        for i,k in enumerate(['train','valid']):
            x=v.pivot(index='epoch',columns='fold',values=k+'_'+col)
            line(ax,x.index,x.mean(1),['训练','内部验证'][i],i)
            ax.fill_between(x.index,x.min(1),x.max(1),color=C[i],alpha=.16)
        ax.set(xlabel='训练轮次',ylabel=lab,xticks=range(1,10));key(ax)
    x=r('netplus_seeds').query("model=='main'");m=r('performance').query("group=='main'").set_index('model')
    c.scatter(x.seed,x.auc,c=C[0],label='单个网络＋肾功能指标')
    c.axhline(m.loc['GRU','auc'],ls='--',color=C[1],label='集成模型＋肾功能指标')
    c.set(xticks=x.seed,xlabel='随机种子',ylabel='AUROC');c.tick_params(axis='x',labelrotation=35)
    c.set_ylim(x.auc.min()-.0005,x.auc.max()+.002);key(c,loc='upper right')
    iv=r('intervals').query("group=='main' and metric=='auc'").set_index('model').loc[['GRU-Standard','GRU-Perm','GRU-Dynamic']]
    d.errorbar(iv.value,range(3),xerr=[iv.value-iv.lo,iv.hi-iv.value],fmt='o',color=C[0],capsize=4)
    d.axvline(0,c='#777',ls='--');d.set_yticks(range(3),['标准 GRU','乱序 GRU','动态树模型'])
    d.set(xlabel='相对对照的 AUROC 差值（95% 置信区间）',ylim=(2.5,-.5))
    finish(f,out,'FigS04_GRU_training')
    f,(a,b)=panel('S5',['后期队列的逐时测量覆盖率','逐时积分梯度绝对值'],11.8,9.7)
    g=r('netplus_ig');order=g.groupby('feature').abs_ig.sum().sort_values(ascending=False).index
    for ax,q,col,unit in [(a,r('netplus_coverage').query("panel=='late'"),'rate','有测量记录的患者比例（%）'),(b,g,'abs_ig','各通道平均绝对积分梯度之和')]:
        x=q.pivot(index='feature',columns='hour',values=col).loc[order]
        if ax==a:x=x*100
        assert x.shape==(29,6) and np.isfinite(x.values).all()
        mat=ax.pcolormesh(x.values,cmap='Blues' if ax==a else 'Oranges',vmin=0,edgecolors='white',lw=.35)
        ax.grid(False);ax.set_yticks(np.arange(len(x))+.5,[长名称.get(v,变量名[v]) for v in x.index]);ax.invert_yaxis()
        for txt in ax.get_yticklabels():
            if '\n' in txt.get_text():
                txt.set_fontsize(8.1);txt.set_linespacing(1.02)
            else:txt.set_fontsize(min(txt.get_fontsize(),43/len(txt.get_text())))
        ax.set_xticks(np.arange(6)+.5,range(1,7));ax.set_xlabel('入 ICU 后时间（h）')
        f.colorbar(mat,ax=ax,fraction=.05,pad=.04).set_label(unit)
    finish(f,out,'FigS05_GRU_heatmaps')
    f,(a,b,c,d)=panel('S6',['不同来源的绝对贡献','逐时动态特征贡献','贡献最大的动态特征','风险与经验覆盖率'])
    h=r('netplus_ig_context').groupby('role').abs_ig.sum()
    v=np.array([g.abs_ig.sum(),h.static,h.renal]);barsets(a,['动态输入','静态输入','肾功能指标'],[('',100*v/v.sum())],'绝对贡献占比（%）')
    a.set_xticks(range(3),['动态输入','静态输入','肾功能指标\n（第二阶段）'])
    t=g.groupby('hour')[['value','mask','elapsed','count']].sum()
    bottom=np.zeros(len(t))
    for i,k in enumerate(t):
        b.bar(t.index,t[k],bottom=bottom,color=C[i],label={'value':'测量值','mask':'缺失掩码','elapsed':'时间间隔','count':'测量次数'}[k]);bottom+=t[k].values
    b.set(xlabel='入 ICU 后时间（h）',ylabel='平均绝对积分梯度之和');b.set_ylim(0,bottom.max()*1.25);key(b,ncol=4,fontsize=8,loc='upper left')
    t=g.groupby('feature').abs_ig.sum().nlargest(10).sort_values()
    c.barh([变量名[k] for k in t.index],t,color=C[0]);c.set_xlabel('平均绝对积分梯度之和')
    for txt in c.get_yticklabels():
        txt.set_fontsize(min(txt.get_fontsize(),37.5/len(txt.get_text())))
    q=r('conformal')
    for i,m in enumerate(list(M)[:4]):
        s=q[q.model==m];line(d,s.nominal,s.overall,M[m],i)
    d.plot([.75,.95],[.75,.95],'--',c='#888');d.set(xlabel='名义覆盖率',ylabel='经验覆盖率')
    d.set_title('图 S6D. 四种模型重新拟合后的覆盖率');key(d)
    finish(f,out,'FigS06_GRU_attribution')


def missing(r,out):
    f,(a,b,c,d)=panel('S7',['入 ICU 后 6 h 时的肌酐结果可见情况','本次住院尚无可见肌酐结果的患者','风险阈值为 10% 时的复核策略','较晚时段队列的截距更新'])
    h=r('clock_groups').query("model=='Direct'").set_index('group').loc[['in_icu','pre_icu_only','unseen']]
    barsets(a,['ICU 内采样\n（2,418 人）','仅入 ICU 前\n（409 人）','结果不可见\n（242 人）'],[('实际观察',100*h.obs),('模型预测',100*h.pred)],'事件率（%）','upper right')
    x=r('performance').query("group in ['unseen','pending','nosample']").set_index(['model','group'])
    mat=lambda k,t:100*np.array([x.loc[k,z][t] for z in ['unseen','pending','nosample']])
    barsets(b,['全部\n（242 人）','已采样待报\n（67 人）','未见合格采样\n（175 人）'],[('实际观察',mat('Direct','observed')),('原模型',mat('Direct','predicted')),('扩展模型',mat('Backup','predicted'))],'事件率（%）','upper center')
    p=r('update36_strategies').query("period=='late' and version=='locked' and threshold==0.10").set_index('strategy').loc[['score_all','visible_review_only','manual_all_unscored']]
    barsets(c,['全部评分','仅可见者评分','缺失者人工复核'],[('复核',p.review),('检出',p.tp),('漏报',p.missed)],'患者人数','upper left')
    p=r('update36_groups').query("period=='latest'").set_index(['version','group'])
    get=lambda k,t:np.array([p.loc[k,h][t] for h in ['all','visible','no_pre']])
    barsets(d,['全部','结果可见','结果不可见'],[('实际观察',100*get('locked','observed')),('更新前',100*get('locked','predicted')),('更新后',100*get('offset','predicted'))],'事件率（%）','upper center')
    finish(f,out,'FigS07_SCr_availability')
def renal(r,out):
    f,(a,b,c,d)=panel('S8',['肾功能特征与区分度','不同肌酐比值组的 SHAP 值','早期开发队列的学习曲线','时间前推及病区留出验证'],12.5,8.3)
    p=r('paired36').query("panel=='late' and metric=='auc'").set_index('ref').loc[['NoCr','Basic41','LinearExt','NoRatio','NoRef','NoChange','WideDirect']]
    a.errorbar(p.estimate,range(len(p)),xerr=[p.estimate-p.lower,p.upper-p.estimate],fmt='o',capsize=3,c=C[0])
    a.set_yticks(range(len(p)),['去除肌酐及扩展项','基础 41 项','线性扩展','去除比值项','去除参考值对数','去除 4 项变化量','宽输入树模型'])
    a.axvline(0,c='#777',ls='--');a.set_xlabel('AUROC 差值（LightGBM 减对照，95% 置信区间）');a.invert_yaxis()
    x=r('explain36_dependence').query("feature=='logratio' and panel=='time'")
    line(b,x['median'],x['mean'],'平均 SHAP 值',0);b.fill_between(x['median'],x.q25,x.q75,color=C[0],alpha=.2,label='四分位区间')
    b.axhline(0,c='#777',lw=.8,ls='--');b.set(xlabel='肌酐与参考值之比的组中位数',ylabel='SHAP 贡献值');key(b)
    t=r('learning')
    for i,g in enumerate(['fit','held']):
        z=t.pivot(index='fraction',columns='fold',values=g)
        line(c,100*z.index,z.mean(1),['训练','留出折'][i],i)
        c.fill_between(100*z.index,z.min(1),z.max(1),color=C[i],alpha=.15)
    c.set(xlabel='各折训练样本使用比例（%）',ylabel='LightGBM 的 AUROC',xticks=[25,50,75,100]);key(c)
    w=r('sensitivity36').query("model=='Direct'").set_index('panel').loc[['forward14','forward17','forward20','cross_Cardiac','cross_Medical','cross_Mixed','cross_SurgOther']]
    d.scatter(w.auc,range(7),c=[C[0]]*3+[C[1]]*4);d.set_yticks(range(7),['2014–16','2017–19','2020+','心脏病区','内科','混合病区','外科及其他'])
    d.axhline(2.5,c='#777',lw=.8,ls='--');d.invert_yaxis();d.set_xlabel('各留出组的 AUROC')
    finish(f,out,'FigS08_Renal_and_transport')
def clinical(r,out):
    f,(a,b,c,d)=panel('S9',['重新应用缺失率超过 30% 的排除标准','入 ICU 后 6 h 起的首发事件','6,699 人中不同参考肌酐定义的比较','尿量判据的敏感性分析'],12.3,8.4)
    x=r('clinical_smd').query("group=='old30_excluded'").set_index('feature').loc[['age','male','ckd','dm','reference_cr','sofa','y','hosp_death']]
    a.scatter(x.smd,range(len(x)),color=C[0]);a.axvline(0,color='#777',ls='--')
    a.set_yticks(range(len(x)),['年龄','男性','慢性肾病','糖尿病','参考肌酐','改良 SOFA','发生事件','院内死亡'])
    a.invert_yaxis();a.set_xlabel('标准化差异（排除组减保留组）')
    z=r('clinical_competing').query("panel=='all' and rule=='recorded'")
    for i,(name,tag) in enumerate(zip(['aki','death',next(k for k in z if 'exit' in k or 'discharge' in k)],['重度肾损伤','先死亡','先出院'])):
        line(b,np.r_[0,z.afterT]+6,100*np.r_[0,z[name]],tag,i)
    b.set(xlabel='入 ICU 后时间（h）',ylabel='累积发生率（%）',xticks=[6,12,18,24]);key(b,loc='upper left')
    x=r('clinical_renal_baseline').query("pop=='full'").iloc[0]
    barsets(c,['主分析','首次值','最低值','最低值免急性判据'],[('',100*x[['primary_same','first_acute','min_acute','min_no_acute']]/x.comparable)],'记录事件比例（%）')
    x=r('clinical_renal_urine').query("pop=='full'").iloc[0];n=np.array([x.assessable,x.post6_assessable])
    barsets(d,['12 h 窗终点在预测后（243 人）','全窗在预测后（190 人）'],[('肌酐或肾脏替代治疗',100*np.array([x.assessable_legacy,x.post6_known_event])/n),('加入尿量判据',100*np.array([x.union_pos,x.post6_union])/n)],'符合判据的患者比例（%）','upper center')
    finish(f,out,'FigS09_Clinical_sensitivity')
def draw(tables,out):
    def r(n):return pd.read_csv(Path(tables)/(DATA[n]+'.csv'))
    settings={k:v for k,v in mpl.rcParamsDefault.items() if k!='backend'}
    settings.update({'font.family':[SANS,ZH],'pdf.fonttype':42,'ps.fonttype':42,'font.size':10.5,'axes.titlesize':11.6,'legend.fontsize':9})
    with mpl.rc_context(settings):
        cpfig(r,out,'Direct','8')
        cpfig(r,out,'GRU','S1')
        for routine in [compare,strict,gru,missing,renal,clinical,grureview]:routine(r,out)




def grureview(r,out):
    f,(a,b,c,d)=panel('S10',['不同阈值下 GRU 的灵敏度和阳性预测值','不同阈值下 GRU 的预警负担','不同阈值下 GRU 检出 1 例事件所需复核人数','不同预测风险组的实际事件率'])
    p=r('fig_policy').query("sample=='late' and model=='GRU'")
    for ax,series,lab in [(a,[('sens','灵敏度'),('ppv','阳性预测值')],'比例'),(b,[('alerts100','每百人预警人数'),('false100','每百人误报人数')],'每 100 人中的预警人数'),(c,[('nne','每检出 1 例所需复核人数')],'检出 1 例事件所需复核人数')]:
        for i,(k,v) in enumerate(series):line(ax,p.threshold,p[k],v,i,None)
        ax.set(xlabel='风险阈值',xticks=[.01,.05,.1,.15,.2,.25,.30],ylabel=lab)
    a.set_ylim(-.04,1.06);key(a,loc='lower right');key(b,loc='upper right')
    h=r('s6_late_risk').set_index(['tag','group'])
    v=[(label,100*h.loc[[(t,g) for g in ['low','middle','high']],'observed'].to_numpy()) for label,t in [('LightGBM','M3direct'),('GRU＋肾功能','Nine_renal')]]
    barsets(d,['<5%','5% 至＜15%','≥15%'],v,'实际事件率（%）','upper left')
    finish(f,out,'FigS10_GRU_review')




def main():
    if not 图像功能.check("libtiff"):
        raise RuntimeError("当前 Pillow 不支持 TIFF 的 LZW 压缩，请安装带 libtiff 的 Pillow。")
    root=BASE/'汇总数据' 
    if not root.is_dir():
        raise FileNotFoundError('缺少“汇总数据”目录。请在仓库根目录运行 python -B -X utf8 reproduce.py --plot --workspace <已完成的工作区>。')
    dest=BASE/'研究图件'
    if len(sys.argv)==3 and sys.argv[1]=='--out':
        dest=Path(sys.argv[2]).resolve()
    orig=dest
    for i in range(1,10000):
        if not dest.exists():break
        dest=orig.with_name(orig.name+' '+str(i))
    dest.mkdir(parents=True)
    print('正在绘制正文图和补图……',flush=True)
    draw_original(root,dest)
    draw(root,dest)
    for stem in FIG.values():
        for ext in ['.png','.pdf']:
            if not (dest/(stem+ext)).is_file():raise IOError(stem)
        if not (dest/'TIFF'/(stem+'.tiff')).is_file():raise IOError(stem+'.tiff')
    print('已生成 8 幅正文图和 10 幅补图，每幅保存为 PNG、PDF 和 TIFF。')
    print('TIFF图件目录：',dest/'TIFF')
    print(dest)
if __name__=='__main__':main()
