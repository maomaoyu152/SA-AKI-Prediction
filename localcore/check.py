"""Compare ten stored evaluation predictions with individual scores.

Only the maximum absolute errors are reported for the tree, GRU and per-seed predictions.
"""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import inference as core

def load_inputs(work):
    k=10
    with np.load(work/"v35/private/candidates/M3direct/main.npz",allow_pickle=False) as data:
        chosen=data["io"][:k]
        reference=data["pred"][:k]
    with np.load(work/"nt34/private/fit/main_Nine.npz",allow_pickle=False) as data:
        if not np.array_equal(chosen,data["io"][:k]): raise RuntimeError("Order mismatch")
        seeds=data["seedpred"][:,:k]
    with np.load(work/"nt34/private/pred_late.npz",allow_pickle=False) as data:
        expected_gru=data["Nine_renal"][:k]
    folder=work/"s9c/v33/private"
    with np.load(folder/"seq.npz",allow_pickle=False) as seq:
        ids=seq["rid"][chosen]
        dyn=seq["x"][chosen,:,:29]
        count=seq["counts"][chosen,:,:29]
        initial=seq["first"][chosen,:29]
        assert list(core.DYNAMIC)==seq["names"].tolist()[:29]
    keys=set(int(j)+1 for j in chosen)
    stat=pd.read_csv(folder/"features.csv",usecols=["rid","era",*core.STATIC],skiprows=lambda i:i>0 and i not in keys,nrows=k)
    if not np.array_equal(ids,stat.rid) or not stat.era.eq("test").all():
        raise RuntimeError("Held-out ordering error")
    cols=["rid","visible1","no_pre","base","last","change","lag","n48","first_source","hist_source"]
    renal=pq.read_table(work/"nt34/private/renal.parquet",columns=cols, filters=[("rid","in",list(ids))]).to_pandas()
    if not np.array_equal(ids,renal.rid): raise RuntimeError("Renal order error")
    def row(names,values):return {name:float(v) for name,v in zip(names,values) if np.isfinite(v)}
    for i in range(k):
        z=renal.iloc[i]
        s=row(core.STATIC,stat.loc[i,list(core.STATIC)].to_numpy(dtype='f'))
        h=[row(core.DYNAMIC,t) for t in dyn[i]]
        c=[row(core.DYNAMIC,t) for t in count[i]]
        r={key:float(z[key]) if np.isfinite(z[key]) else None for key in ('base','last','change','lag','n48','visible1')}
        r["source"]="first" if z.first_source else "hist" if z.hist_source else "week"
        f=row(core.DYNAMIC,initial[i])
        yield dict(static=s,hourly=h,counts=c,first=f,renal=r),reference[i],expected_gru[i],seeds[:,i]
def replay(work):
    errors=[]
    for case,tree,gru,seeds in load_inputs(work):
        predictions=core.predict(case)
        st,x,n,r,tx=core.prepare(case)
        _,p=core._models()
        args=core._network_inputs(st,x,n,p)
        raw=np.array([core._network(seed,p,*args) for seed in range(3101,3111)])
        errors.append([abs(predictions["lightgbm"]-tree),abs(predictions["gru"]-gru),max(abs(raw-seeds))])
    maximum=np.max(errors,axis=0)
    print("Maximum errors for tree, two-stage GRU and single seeds:",*maximum)
    assert np.all(maximum<[1e-10,1e-6,1e-6]) and len(errors)==10
def unit():
    case={"static":{"age":61,"male":0,"dm":1,"hf":0,"ht":1,"ckd":0,"cirrhosis":0},
          "hourly":[{"l_SCr":1.0,"v_MAP":77},{"v_HR":82},{},{},{"l_SCr":1.2,"v_MAP":83},{}],
          "renal":{"base":1.0,"source":"week","last":1.2,"change":.2,"lag":1.7,"n48":2,"visible1":0}}
    s,x,n,r,tx=core.prepare(case)
    st,v,elapsed,c,_=core._network_inputs(s,x,n,core._models()[1])
    assert np.allclose(tx[37:41],[.2,np.nan,6,np.nan],equal_nan=True)
    assert np.allclose(elapsed[:,14],np.array([1,1,2,3,4,1])/6)
    assert np.allclose(c[:,14],np.log1p([1,0,0,0,1,0]))
    assert np.all(np.isfinite(st)) and np.allclose(r,[0,0,0,np.log(1.2),.2,0,np.log1p(1.7),np.log1p(2),0,0])
    for key,val in [('hourly',[{}]*5),('counts',[{'v_MAP':2}]+[{}]*5),('hourly',[{'v_HR':-1}]+[{}]*5),('renal',dict(case['renal'],n48=0)),('static',dict(case['static'],age=90))]:
        try:core.prepare(dict(case,**{key:val}))
        except ValueError:continue
        raise RuntimeError("Input checks failed")
    print('Synthetic checks passed')
if __name__=="__main__":
    unit()
    replay(Path(sys.argv[1]))

