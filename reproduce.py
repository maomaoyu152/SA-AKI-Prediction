"""Run the revision analysis in an isolated, authorized workspace.

No argument performs source checks only. The --run flag opts into a complete
re-extraction and model training. The --plot flag renders a prior run only.
"""
from pathlib import Path
import argparse
import ast
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "analysis"
PLOT = ROOT / "figures" / "render.py"
# Historical order, one fresh Python interpreter per step. Some imported
# research modules construct their datasets or change directory at import.
EXTRACT = ["code/extract.py", "code/eligibility.py"]
STEPS = [
    "v331/orders.py", "v331/prep.py", "v331/stopcheck.py",
    "v331/ed_extract.py", "v331/pairs.py", "v331/kidney.py", "v331/screen.py",
    "s9c/prep_c.py", "s9c/profile_c.py", "s9c/competing_c.py", "s9c_renal/renal.py",
    "s9c/fit_c.py", "s9c/no_tx_c.py", "nt34/kidney34.py", "nt34/learn34.py",
    "nt34/cal34.py dev", "nt34/cal34.py full", "nt34/cal34.py late",
    "nt34/matched34.py", "nt34/clinical34.py", "nt34/drift34.py", "nt34/qc34.py",
    "v35/core35.py", "v35/estimate35.py", "v35/compact35.py",
    "v35/candidate35.py", "v35/audit35.py", "v35/sensitivity35.py",
    "v35/clinical35.py", "v36/base36.py", "v36/audit36.py", "v36/fit36.py",
    "v36/challenge36.py", "v36/original36.py", "v36/explain36.py",
    "v36/explain36_sensitivity.py", "v36/update36_eval.py",
    "plus36/gate.py", "plus36/clinical.py", "plus36/clinical_renal.py",
    "plus36/clinical_word.py", "plus36/netplus.py", "plus36/netplus_verify.py",
    "plus36/netplus_ig.py", "plus36/netplus_igcheck.py", "plus36/model36.py",
    "plus36/assess.py", "plus36/check_model.py", "plus36/compare.py",
    "plus36/model_tables.py", "plus36/orig_data.py", "plus36/clinical_check.py",
]
DIRECTORIES = ("private", "tables", "report", "test", "qc")
TABLES = {
    "icu": "d_items icustays chartevents procedureevents inputevents outputevents",
    "hosp": "patients admissions labevents microbiologyevents emar diagnoses_icd omr "
            "pharmacy prescriptions poe poe_detail",
}
ANALYSIS_EXTENSIONS = {".py", ".sql", ".md"}


def require_file(path):
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Expected a regular file at {path}")
    return path


def plot_spec():
    """Extract the mapping from the plot script without starting matplotlib."""
    tree = ast.parse(require_file(PLOT).read_text(encoding="utf-8-sig"))
    constants = {
        item.targets[0].id: ast.literal_eval(item.value)
        for item in tree.body
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id in {"DATA", "FIG"}
    }
    keys = {"clinical_flow", "cap"}
    for item in ast.walk(tree):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
            if item.func.id == "_read":
                keys.add("fig_" + ast.literal_eval(item.args[1]))
            elif item.func.id == "r":
                keys.add(ast.literal_eval(item.args[0]))
    inputs = {key: constants["DATA"][key] for key in sorted(keys)}
    files = list(constants["FIG"].values())
    if len(inputs) != 36 or len(set(files)) != 18:
        raise RuntimeError("Review the changed plot inputs and figure list")
    return inputs, files


def inspect_sources():
    files = sorted(p for p in CODE.rglob("*") if p.is_file()
                   and p.suffix in ANALYSIS_EXTENSIONS and "__pycache__" not in p.parts)
    for f in files + [PLOT]:
        require_file(f)
        if f.suffix == ".py":
            compile(f.read_bytes(), str(f), "exec")
    for folder, steps in (("legacy", EXTRACT), ("work", STEPS)):
        for step in steps:
            require_file(CODE / folder / step.split()[0])
    for f in ("legacy/code/eligibility.sql", "legacy/code/kidney.sql",
              "workflow/db_guard.py", "workflow/qc.py", "work/nt34/plan.md",
              "work/nt34/supplement.md", "work/v35/plan.md", "work/v36/plan36.md",
              "work/plus36/plan.md"):
        require_file(CODE / f)
    inputs, names = plot_spec()
    print(f"Source check: {len(files)} study files, {len(STEPS)+len(EXTRACT)} steps, "
          f"{len(inputs)} plot tables and {len(names)} figures.")
    return files


def check_outside(path):
    if path == ROOT or ROOT in path.parents or path in ROOT.parents:
        raise ValueError("Use a workspace separate from this source checkout")
    if "'" in str(path):
        raise ValueError("Use paths without apostrophes for the local SQL tools")


def inputs_present(mimic, ed):
    changelog = require_file(mimic / "CHANGELOG.txt").read_text(encoding="utf-8-sig")
    if "MIMIC-IV v3.1" not in changelog[:80]:
        raise ValueError("Expected MIMIC-IV 3.1")
    for folder, tables in TABLES.items():
        for table in tables.split():
            require_file(mimic / folder / (table + ".csv.gz"))
    with ZipFile(require_file(ed)) as archive:
        for table in ("edstays", "pyxis"):
            archive.getinfo(f"mimic-iv-ed-2.2/ed/{table}.csv.gz")


def stage(files, work):
    work.mkdir(parents=True, exist_ok=False)
    for src in files:
        target = work / src.relative_to(CODE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    for subdir in DIRECTORIES:
        (work / "work" / "plus36" / subdir).mkdir()


def run_analysis(files, work, spill, mimic, ed):
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Do not disable study assertions")
    for loc in (work, spill, mimic, ed):
        check_outside(loc)
    for a in (work, spill):
        if a.exists():
            raise FileExistsError(f"Choose a fresh path: {a}")
        for b in (spill if a == work else work, mimic, ed):
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("Keep study, data and spill folders separate")
    inputs_present(mimic, ed)
    spill.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(spill).free <= 20 * 1024**3:
        raise OSError("Insufficient free space for initial extraction")
    stage(files, work)
    env = os.environ.copy()
    env.pop("RESUME_CLEAN", None)
    env.pop("PYTHONPATH", None)
    env.update({
        "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
        "MIMIC_ROOT": str(mimic), "MIMIC_ED_ZIP": str(ed), "SA_AKI_SPILL": str(spill),
        "AKI_WORK": str(work / "legacy"), "V33_WORK": str(work / "legacy"),
        "SA_V33_WORK": str(work / "legacy"), "V331_WORK": str(work / "work/v331"),
        "S9C_ROOT": str(work / "work/s9c"), "PLUS_WORK": str(work / "work"),
        "TEMP": str(spill), "TMP": str(spill), "TMPDIR": str(spill),
    })
    for folder, steps in (("legacy", EXTRACT), ("work", STEPS)):
        for step in steps:
            print(f"Running {step}", flush=True)
            subprocess.run([sys.executable, "-B", "-X", "utf8", *step.split()],
                           cwd=work / folder, env=env, check=True)
    subprocess.run([sys.executable, "-I", str(work / "workflow/qc.py"), "check",
                    "plus36/check_models.json"], cwd=work / "work", env=env, check=True)


def plot(work):
    inputs, names = plot_spec()
    source = work / "work" / "plus36" / "tables"
    plot_dir = work / "plot"
    data_dir = plot_dir / "汇总数据"
    for key in inputs:
        require_file(source / f"{key}.csv")
    plot_dir.mkdir(exist_ok=False)
    data_dir.mkdir()
    for key, basename in inputs.items():
        shutil.copyfile(source / f"{key}.csv", data_dir / (basename + ".csv"))
    shutil.copyfile(PLOT, plot_dir / "render.py")
    subprocess.run([sys.executable, "-B", "-X", "utf8", "render.py", "--out", "output"],
                   cwd=plot_dir, check=True)
    for name in names:
        for suffix in (".pdf", ".png", ".tiff"):
            sub = "TIFF" if suffix == ".tiff" else ""
            require_file(plot_dir / "output" / sub / (name + suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="process protected data and fit models")
    mode.add_argument("--plot", action="store_true", help="render tables from a completed run")
    parser.add_argument("--workspace", type=Path, help="authorized analysis destination")
    parser.add_argument("--spill", type=Path, help="new temporary directory on a secure volume")
    parser.add_argument("--mimic", type=Path, help="MIMIC-IV 3.1 root")
    parser.add_argument("--ed", type=Path, help="MIMIC-IV-ED 2.2 ZIP")
    args = parser.parse_args()
    files = inspect_sources()
    if not (args.run or args.plot):
        print("No analysis or data access. Use --help to review the other modes.")
        return
    if not args.workspace:
        parser.error("--workspace is required")
    work = args.workspace.resolve()
    check_outside(work)
    if args.run:
        if not all((args.mimic, args.ed, args.spill)):
            parser.error("--run requires --mimic, --ed and --spill")
        run_analysis(files, work, args.spill.resolve(), args.mimic.resolve(), args.ed.resolve())
    else:
        plot(work)


if __name__ == "__main__":
    main()

