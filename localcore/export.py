"""Package final estimator parameters only from an authorized local study work directory.

Usage: python export.py PATH_TO_WORK
Only weights and aggregate fitted transforms are written. Never publish weights/.
"""
import ast
import csv
import sys
from pathlib import Path
import numpy as np
from inference import DYNAMIC, STATIC, CHANGE, LIMITS, RENAL_FEATURES

def export(work, out):
    direct = work / "v35/private/candidates/M3direct"
    net = work / "nt34/private/fit/main_Nine"
    renal = work / "nt34/private/map_Nine_renal.npz"
    with (work / "v36/tables/variants36.csv").open(encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["variant"]=="Direct")
    fields = [*STATIC, *("Last_"+k for k in DYNAMIC), *("Change_"+k for k in CHANGE), *RENAL_FEATURES]
    if row["features"].split() != fields:
        raise ValueError("Unexpected feature order for the 51-input model.")
    with np.load(work/"s9c/v33/private/seq.npz",allow_pickle=False) as seq:
        if seq["names"][:29].tolist()!=list(DYNAMIC):
            raise ValueError("GRU variable order is inconsistent.")
    code = ast.parse((work/"s9c/code/mapping.py").read_text(encoding="utf-8-sig"))
    rules = next(ast.literal_eval(node.value) for node in code.body if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","")=="LIMITS")
    if rules != LIMITS:
        raise ValueError("Clinical measurement limits differ from this model.")
    def arrays(file, specs):
        data = {}
        with np.load(file,allow_pickle=False) as pack:
            for key,size in specs.items():
                a = pack[key]
                if a.shape!=size or not np.isfinite(a).all():
                    raise ValueError("Invalid fitted parameter "+key)
                data[key] = a
        return data
    scales = arrays(net/"scale_3101.npz", {"fill":(8,), "sm":(8,), "sd":(8,), "center":(29,), "scale":(29,)})
    calibration = arrays(renal, {"fill":(10,), "mean":(10,), "scale":(10,), "b":(12,)})
    tree_params = arrays(direct/"main.npz", {"fill0":(51,), "b":(2,)})
    params = {**{"scale_"+k:v for k,v in scales.items()},
              **{"kidney_"+k:v for k,v in calibration.items()},
              **{"tree_"+k:v for k,v in tree_params.items()}}
    for seed in range(3101,3111):
        weights = arrays(net/f"{seed}_9.npz", {"xw":(29,), "xb":(29,), "hw.weight":(32,29), "hw.bias":(32,),
                         "rnn.weight_ih":(96,116), "rnn.weight_hh":(96,32), "rnn.bias_ih":(96,), "rnn.bias_hh":(96,),
                         "head.0.weight":(16,40), "head.0.bias":(16,), "head.3.weight":(1,16), "head.3.bias":(1,)})
        params.update({f"{seed}_{k}":v for k,v in weights.items()})
    tree = (direct/"main.txt").read_bytes()
    if not tree.startswith(b"tree") or tree.count(b"\nTree=")!=144:
        raise ValueError("Wrong LightGBM model.")
    out.mkdir(exist_ok=False)
    (out/"lightgbm.txt").write_bytes(tree)
    np.savez_compressed(out/"parameters.npz",**params)

if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("Usage: python export.py PATH_TO_WORK")
    export(Path(sys.argv[1]),Path(__file__).parent/"weights")
