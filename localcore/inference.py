"""Research-only, local, one-person inference. No raw database access or logging.

Inputs must be prepared using the same study inclusion and availability rules.
The network uses the 29 preprocessed hourly values at each of six hours, not
an irregular series of unfiltered source records. See the input contract.
"""
from functools import lru_cache
from pathlib import Path
import math
import numpy as np

STATIC = ('age','male','dm','hf','ht','ckd','cirrhosis','bmi')
CHANGE = ('l_SCr','l_BUN','v_MAP','l_lactate')
RENAL_FEATURES = ('stage','unseen','logbase','logratio','delta','delta_missing','delay','freq','hist','first')
LIMITS = {'v_HR':(10,300),'v_SBP':(20,350),'v_DBP':(5,220),'v_MAP':(10,250),
          'v_RR':(1,100),'v_SpO2':(10,100),'v_Temp':(25,45),'l_WBC':(.01,500),
          'l_RBC':(.1,10),'l_PLT':(1,2500),'l_Hb':(1,30),'l_RDW':(5,55),
          'l_AG':(-10,80),'l_lactate':(.1,50),'l_SCr':(.1,40),'l_PT':(2,300),
          'l_PTT':(5,400),'l_INR':(.3,50),'l_albumin':(.1,8),'l_BUN':(1,400),
          'l_K':(1,12),'l_Na':(90,200),'l_TBil':(0,100),'l_HCO3':(1,70),
          'l_glucose':(5,2000),'l_Cl':(50,160),'l_pH':(6.4,8.1),'l_pCO2':(5,250),
          'l_Hct':(3,85)}
DYNAMIC = tuple(LIMITS)
WEIGHTS = Path(__file__).resolve().parent / "weights"

def _keys(d,name,allowed,required=()):
    if not isinstance(d,dict) or set(d).difference(allowed) or not set(required).issubset(d):
        raise ValueError("字段缺少或不在规定范围内："+name)

def _number(value,key,low,high,optional=False,integer=False):
    if value is None and optional:
        return np.nan
    if not isinstance(value,(float,int,np.number,np.bool_)):
        raise ValueError("数值字段格式有误："+key)
    try:
        v=float(value)
    except (ValueError,TypeError,OverflowError):
        raise ValueError("无效数值："+key) from None
    if not math.isfinite(v) or not low<=v<=high or (integer and not v.is_integer()):
        raise ValueError("请核对数值范围和单位："+key)
    return v

def _renal(r):
    _keys(r,"renal",("base","source","last","change","lag","n48","visible1"),
          ("base","source","n48","visible1"))
    b=_number(r["base"],"base",.1,40)
    src=r["source"]
    if src not in ("hist","week","first"):
        raise ValueError("参考肌酐来源应为 hist、week 或 first。")
    a=_number(r.get("last"),"last",.1,40,optional=True)
    ch=_number(r.get("change"),"change",-39.9,39.9,optional=True)
    h=_number(r.get("lag"),"lag",0,365*24+6,optional=True)
    n=_number(r["n48"],"n48",0,48*3600+1,integer=True)
    one=_number(r["visible1"],"visible1",0,1,integer=True)
    unseen=math.isnan(a)
    if unseen and (not math.isnan(h) or not math.isnan(ch) or n or one):
        raise ValueError("同次住院无可见肌酐时，间隔与变化量留空，近48小时次数与已见1期填0。")
    if not unseen:
        if math.isnan(h) or (n>0)!=(h<=48):
            raise ValueError("最近肌酐采样时间和近48小时采样次数不一致。")
        if n>=2 and math.isnan(ch):
            raise ValueError("近48小时有多次采样，请填写末次肌酐减此前48小时最低值。")
        if not math.isnan(ch) and not .1-1e-6<=a-ch<=40+1e-6:
            raise ValueError("请核对肌酐变化量和单位。")
    return np.array([one,unseen,np.log(np.clip(b,.2,15)),np.log(np.clip(a/b,.25,5)),
                     np.clip(ch,-2,3),math.isnan(ch),np.log1p(np.clip(h,0,72)),
                     np.log1p(n),src=="hist",src=="first"],dtype=np.float64)

def prepare(payload):
    """Build 8 static + 6×29 hourly + 4 differences + 10 renal predictors."""
    _keys(payload,"payload",("static","hourly","counts","first","renal"),("static","hourly","renal"))
    s=payload["static"]
    _keys(s,"static",STATIC,STATIC[:-1])
    static=np.array([_number(s["age"],"age",18,89,integer=True),
                     *(_number(s[k],k,0,1,integer=True) for k in STATIC[1:-1]),
                     _number(s.get("bmi"),"bmi",.01,300,optional=True)],dtype=np.float32)
    h=payload["hourly"]
    c=payload.get("counts",[{} for _ in range(6)])
    first=payload.get("first",{})
    _keys(first,"first",DYNAMIC)
    if not all(isinstance(a,(list,tuple)) and len(a)==6 for a in (h,c)):
        raise ValueError("请按顺序提供第1至6小时的数据。")
    x=np.full((6,29),np.nan,dtype=np.float32)
    n=np.zeros((6,29),dtype=np.float32)
    for i in range(6):
        _keys(h[i],"hourly",DYNAMIC)
        _keys(c[i],"counts",DYNAMIC)
        for j,k in enumerate(DYNAMIC):
            x[i,j]=_number(h[i].get(k),k,*LIMITS[k],optional=True)
            observed=np.isfinite(x[i,j])
            n[i,j]=_number(c[i].get(k,int(observed)),k+" count",0,3601,integer=True)
            if observed!=(n[i,j]>0):
                raise ValueError("测量值与次数不匹配："+k)
    observed=np.isfinite(x)
    last=x[5-observed[::-1].argmax(axis=0),np.arange(29)]
    changes=[]
    for k in CHANGE:
        j=DYNAMIC.index(k)
        ix=np.flatnonzero(observed[:,j])
        if len(ix)<2:
            changes.append(np.nan)
            continue
        i=ix[0]
        if n[i,j]>1 and first.get(k) is None:
            raise ValueError("首个有记录的小时含多次测量，请补充该指标首个可见值："+k)
        v=np.float32(_number(first.get(k,x[i,j]),"first "+k,*LIMITS[k]))
        if n[i,j]==1 and v!=x[i,j]:
            raise ValueError("首个测量值与逐时记录不符："+k)
        changes.append(last[j]-v)
    renal=_renal(payload["renal"])
    tree_x=np.concatenate([static,last,np.asarray(changes,dtype=np.float32),renal])
    return static,x,n,renal,tree_x

@lru_cache(maxsize=1)
def _models():
    import lightgbm as lgb
    with np.load(WEIGHTS/"parameters.npz", allow_pickle=False) as data:
        params={k:data[k] for k in data}
    tree=lgb.Booster(model_str=(WEIGHTS/"lightgbm.txt").read_text(encoding="utf8"))
    if tree.num_feature()!=51 or tree.num_trees()!=144:
        raise RuntimeError("未加载指定的51项输入模型。")
    return tree,params

def _network_inputs(s,x,n,p):
    s=(np.where(np.isfinite(s),s,p["scale_fill"])-p["scale_sm"])/p["scale_sd"]
    seen=np.isfinite(x)
    values=np.where(seen,(x-p["scale_center"])/p["scale_scale"],0)
    elapsed=np.ones_like(x)
    for hour in range(1,6):
        elapsed[hour]+=elapsed[hour-1]*(~seen[hour-1])
    return values,seen.astype('f'),elapsed/6,np.log1p(n),s

def _sigmoid(z):
    return 1 / (1+np.exp(-np.clip(z,-80,80)))

def _network(seed,p,values,seen,elapsed,count,s):
    """One frozen 9-epoch network; gate order matches torch.nn.GRUCell."""
    key=str(seed)+"_"
    def get(name): return p[key+name]
    h=np.zeros(32,dtype=np.float32)
    last=np.zeros(29,dtype=np.float32)
    for t in range(6):
        v,m,d,f=values[t],seen[t],elapsed[t],count[t]
        dx=np.exp(-np.maximum(get("xw")*d+get("xb"),0))
        dh=np.exp(-np.maximum(get("hw.weight")@d+get("hw.bias"),0))
        last=m*v+(1-m)*last
        u=np.concatenate((m*v+(1-m)*dx*last,m,d,f))
        h=dh*h
        ir,iz,ig=np.split(get("rnn.weight_ih")@u+get("rnn.bias_ih"),3)
        hr,hz,hg=np.split(get("rnn.weight_hh")@h+get("rnn.bias_hh"),3)
        reset=_sigmoid(ir+hr)
        update=_sigmoid(iz+hz)
        proposed=np.tanh(ig+reset*hg)
        h=proposed+update*(h-proposed)
    hidden=np.maximum(get("head.0.weight")@np.concatenate([h,s])+get("head.0.bias"),0)
    return float(_sigmoid(float((get("head.3.weight")@hidden+get("head.3.bias"))[0])))

def predict(payload):
    """Return two calibrated research probabilities in [0,1], no persistence."""
    s,x,n,renal,tree_x=prepare(payload)
    model,p=_models()
    features=np.where(np.isfinite(tree_x),tree_x,p["tree_fill0"]).reshape(1,51)
    raw_logit=model.predict(features,num_threads=1,raw_score=True)[0]
    logits_limit=math.log((1-1e-10)/1e-10)
    b=p["tree_b"]
    lightgbm=float(_sigmoid(b[0]+b[1]*np.clip(raw_logit,-logits_limit,logits_limit)))
    pack=_network_inputs(s,x,n,p)
    mean_prob=np.mean([_network(seed,p,*pack) for seed in range(3101,3111)])
    mean_prob=np.clip(mean_prob,1e-10,1-1e-10)
    r=(np.where(np.isfinite(renal),renal,p["kidney_fill"])-p["kidney_mean"])/p["kidney_scale"]
    b=p["kidney_b"]
    gru=float(_sigmoid(b[0]+b[1]*np.log(mean_prob/(1-mean_prob))+r@b[2:]))
    if not (math.isfinite(lightgbm) and math.isfinite(gru)):
        raise RuntimeError("预测未返回有限数值。")
    return {"lightgbm":lightgbm,"gru":gru}

