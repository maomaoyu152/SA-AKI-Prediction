"""Pack the two frozen research estimators as private UTF-8 JSON for offline use.

Usage: python localcore/browser_export.py OUTPUT
Choose a new file in a restricted, non-repository directory. Never publish it.
"""
import base64
import hashlib
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent
VERSION = "SA-AKI/v3.6/Direct144+Nine3101-3110-renal/browser-v1"
SOURCE = {
    "lightgbm.txt": "d004ad59c53f7e1ef19ba8de3e8d652bd3879b032fd6122ec9ed698ade8c10d2",
    "parameters.npz": "0a9c98b1e9f33b8520f4c6dd6e9b37f8f539b6cfd94c412ccb0b144093ea95c5",
}
SHAPES = {
    "scale_fill": (8,), "scale_sm": (8,), "scale_sd": (8,),
    "scale_center": (29,), "scale_scale": (29,),
    "tree_fill0": (51,), "tree_b": (2,), "kidney_fill": (10,),
    "kidney_mean": (10,), "kidney_scale": (10,), "kidney_b": (12,),
}
for seed in range(3101, 3111):
    for name, shape in {
        "xw": (29,), "xb": (29,), "hw.weight": (32, 29), "hw.bias": (32,),
        "rnn.weight_ih": (96, 116), "rnn.weight_hh": (96, 32),
        "rnn.bias_ih": (96,), "rnn.bias_hh": (96,),
        "head.0.weight": (16, 40), "head.0.bias": (16,),
        "head.3.weight": (1, 16), "head.3.bias": (1,),
    }.items():
        SHAPES[f"{seed}_{name}"] = shape


def compact(node):
    """Only numeric splits and leaf logits are needed after feature imputation."""
    if "leaf_value" in node:
        return node["leaf_value"]
    if (node["decision_type"] != "<=" or node["missing_type"] != "None"
            or not 0 <= node["split_feature"] < 51):
        raise ValueError("Unsupported tree split")
    return [node["split_feature"], node["threshold"],
            compact(node["left_child"]), compact(node["right_child"])]


def export(output):
    target = output.resolve()
    if (output.is_symlink() or target.suffix.lower() != ".json"
            or ROOT.parent in target.parents or any((p / ".git").exists() for p in target.parents)):
        raise ValueError("Use a private .json file outside the source tree and any repository.")
    if target.exists():
        raise FileExistsError("Choose a new file. Existing models will not be overwritten.")
    weights = ROOT / "weights"
    for filename, expected in SOURCE.items():
        if hashlib.sha256((weights / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected source version: {filename}")
    tree = lgb.Booster(model_str=(weights / "lightgbm.txt").read_text("utf-8"))
    model = tree.dump_model()
    if (tree.num_feature() != 51 or tree.num_trees() != 144 or model["average_output"]
            or model["objective"] != "binary sigmoid:1" or model["num_tree_per_iteration"] != 1):
        raise ValueError("Unexpected LightGBM model")
    trees = [compact(t["tree_structure"]) for t in model["tree_info"]]
    arrays = {}
    with np.load(weights / "parameters.npz", allow_pickle=False) as data:
        if set(data.files) != set(SHAPES) or len(data.files) != len(SHAPES):
            raise ValueError("Unexpected parameter names")
        for key, shape in SHAPES.items():
            a = data[key]
            dtype = "<f8" if key.startswith(("tree_", "kidney_")) else "<f4"
            if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
                raise ValueError(f"Invalid parameter: {key}")
            if key in ("scale_sd", "scale_scale", "kidney_scale") and not (a > 0).all():
                raise ValueError(f"Invalid scale: {key}")
            # Row-major IEEE-754 arrays, little endian. No training rows or paths.
            arrays[key] = base64.b64encode(a.tobytes(order="C")).decode("ascii")
    package = {"version": VERSION, "trees": trees, "arrays": arrays}
    raw = json.dumps(package, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with target.open("xb") as stream:
        stream.write(raw)
    print(f"bytes={len(raw)} sha256={hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python localcore/browser_export.py OUTPUT")
    export(Path(sys.argv[1]))
