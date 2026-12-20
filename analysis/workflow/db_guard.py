"""Open DuckDB with a validated, separate spill directory before user queries."""
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(os.environ['SA_AKI_SPILL'])

def directory(task, database, reserve_bytes):
    if not ROOT.is_absolute() or not ROOT.is_dir():
        raise OSError("private spill root unavailable")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be the estimated space needed")
    for part in (task, database):
        if (not isinstance(part,str) or part in ("", ".", "..") or
            part.strip(" .") != part or any(c in part for c in '\\/:*?"<>|') or Path(part).is_reserved()):
            raise ValueError("invalid directory component")
    path = ROOT / task / database
    def check():
        real = path.resolve()
        if real != path.absolute() or ROOT not in real.parents:
            raise OSError("unexpected spill directory redirection")
        if shutil.disk_usage(ROOT).free < reserve_bytes:
            raise OSError("insufficient space in spill directory")
    check()
    path.mkdir(parents=True, exist_ok=True)
    check()
    with tempfile.TemporaryFile(dir=str(path)) as f:
        f.write(b"qc")
        f.flush()
    return path

def connect(task, database, reserve_bytes, db=":memory:", read_only=True):
    import duckdb
    path = directory(task, database, reserve_bytes)
    con = duckdb.connect(str(db), read_only=read_only and str(db)!=":memory:",
                         config={"temp_directory":str(path)})
    try:
        setting = con.execute("SELECT current_setting('temp_directory')").fetchone()[0]
        if Path(setting).resolve() != path:
            raise OSError("DuckDB did not accept the spill directory")
        return con
    except BaseException:
        con.close()
        raise
