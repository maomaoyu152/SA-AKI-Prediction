"""Local, scoped research QC. No external calls. Python 3.9+."""
import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

VERSION = "2026.12.13-v1"
PROFILES = {
    "trial": {"eligible_end", "baseline_end","event"},
    "prediction": {"available_end","event"},
    "split": {"fold","subject","part"},
    "image": {"fold","subject","part","source"},
    "numbers": {"ref","raw","shown","places","scale"},
    "flow": {"ref","incoming","excluded","remaining"},
    "donor": {"ref","donors","units","method"},
    "balance": {"ref","smd","limit"},
    "interval": {"ref","lower","estimate","upper","measure"},
}
def require(test, code):
    if not test:
        raise ValueError(code)

def number(s):
    require(isinstance(s,str) and 0 < len(s) <= 80, "MISSING_NUMBER")
    try:
        d = Decimal(s)
        require(d.is_finite() and abs(d.adjusted()) < 100, "NONFINITE_OR_RANGE")
        return d
    except InvalidOperation:
        raise ValueError("BAD_NUMBER")

def count(s):
    require(s.isascii() and s.isdigit() and len(s)<=18, "BAD_COUNT")
    return int(s)

def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
        return h.hexdigest()

def load_json(p):
    require(p.stat().st_size <= 1048576, "SPEC_TOO_LARGE")
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "DUPLICATE_KEY")
        return dict(pairs)
    return json.loads(p.read_text(encoding="utf-8-sig"),object_pairs_hook=unique)

def local(base, name):
    require(isinstance(name,str) and name and ":" not in name and not Path(name).anchor, "LOCAL_PATH_REQUIRED")
    p=(base/name).resolve()
    require(p.is_relative_to(base) and p.is_file(), "LOCAL_FILE_REQUIRED")
    return p

def scan(path, mode, expected):
    require(mode in PROFILES and type(expected) is int and expected>0,"BAD_PROFILE_OR_EXPECTED")
    bad, warn, seen, parts, refs = {}, {}, {}, {}, set()
    def add(code,warning=False):
        dest=warn if warning else bad
        dest[code]=dest.get(code,0)+1
    n=0
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames or []
        require(len(fields)==len(set(fields)) and set(fields)==PROFILES[mode], "COLUMN_MISMATCH")
        for row in reader:
            n+=1
            try:
                require(None not in row and all(v is not None and v.strip() for v in row.values()),"MISSING_FIELD")
                r={k:v.strip() for k,v in row.items()}
                if "ref" in r:
                    require(r["ref"] not in refs, "DUPLICATE_REF")
                    refs.add(r["ref"])
                if mode in ("trial","prediction"):
                    for key in ("eligible_end","baseline_end","available_end"):
                        if key in r and number(r[key])>0:
                            add("AFTER_ZERO_"+key.upper())
                    if r["event"]!="NONE":
                        event=number(r["event"])
                        if event<=0:
                            add("EVENT_BEFORE_ZERO" if event<0 else "EVENT_ORDER_UNRESOLVED")
                elif mode in ("split","image"):
                    fold,part=r["fold"],r["part"]
                    require(part in ("train","valid","test"),"BAD_PART")
                    parts.setdefault(fold,set()).add(part)
                    for key in ("subject","source"):
                        if key not in r:
                            continue
                        token=(fold,key,r[key])
                        if seen.setdefault(token,part)!=part:
                            add("CROSS_PART_"+key.upper())
                elif mode=="numbers":
                    dp=count(r["places"])
                    require(dp<=12 and r["scale"] in ("1","100"),"BAD_DISPLAY")
                    raw=number(r["raw"])*int(r["scale"])
                    if raw.quantize(Decimal(1).scaleb(-dp),rounding=ROUND_HALF_UP)!=number(r["shown"]):
                        add("NUMBER_MISMATCH")
                elif mode=="flow":
                    if count(r["incoming"])!=count(r["excluded"])+count(r["remaining"]):
                        add("FLOW_MISMATCH")
                elif mode=="donor":
                    donors,units=count(r["donors"]),count(r["units"])
                    require(0<donors<=units and r["method"] in ("donor","clustered","independent"),"BAD_DONOR_SPEC")
                    if units>donors and r["method"]=="independent":
                        add("PSEUDOREPLICATION")
                    if donors==1:
                        add("SINGLE_DONOR_REVIEW",True)
                elif mode=="balance":
                    limit=number(r["limit"])
                    require(limit>0,"BAD_LIMIT")
                    if abs(number(r["smd"]))>limit:
                        add("IMBALANCE_REVIEW",True)
                elif mode=="interval":
                    lo,mid,hi=[number(r[k]) for k in ("lower","estimate","upper")]
                    require(r["measure"] in ("ratio","probability","other"),"BAD_MEASURE")
                    if not lo<=mid<=hi:
                        add("INTERVAL_ORDER")
                    if (r["measure"]=="ratio" and lo<0) or (r["measure"]=="probability" and (lo<0 or hi>1)):
                        add("INTERVAL_RANGE")
            except ValueError as exc:
                add(str(exc))
            except InvalidOperation:
                add("BAD_PRECISION")
    if n!=expected:
        add("COVERAGE_MISMATCH")
    for group in parts.values():
        if "train" not in group or len(group)<2:
            add("SPLIT_INCOMPLETE")
    return dict(profile=mode,rows=n,expected=expected,errors=bad,warnings=warn)

def write_json(path,obj):
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)
    os.replace(f.name,path)

def run(spec, action):
    spec=spec.resolve()
    base=spec.parent
    before=digest(spec)
    data=load_json(spec)
    require(isinstance(data,dict) and set(data)=={"run","checks","evidence"},"SPEC_KEYS")
    tag=data["run"]
    require(isinstance(tag,str) and tag.strip() and len(tag)<=100, "RUN_ID")
    items=data["checks"]
    require(isinstance(items,list) and items and isinstance(data["evidence"],list) and data["evidence"],"EMPTY_PLAN")
    out=spec.with_suffix(spec.suffix+".qc.json")
    files=[]
    for item in items:
        require(isinstance(item,dict) and set(item)=={"profile","csv","expected"},"CHECK_KEYS")
        p=local(base,item["csv"])
        require(p.suffix.lower()==".csv","CSV_REQUIRED")
        files.append(p)
    for name in data["evidence"]:
        p=local(base,name)
        require(p.stat().st_size<=16*1024*1024,"USE_SMALL_EVIDENCE")
        files.append(p)
    require(out not in files and not out.is_symlink() and spec not in files,"OUTPUT_COLLISION")
    def fingerprint():
        return [digest(spec),digest(Path(__file__))]+[digest(p) for p in files]
    hashes=fingerprint()
    require(before==hashes[0],"INPUT_CHANGED")
    if out.exists():
        previous=load_json(out)
        require(isinstance(previous,dict) and previous.get("format")=="local-research-qc-1","RESERVED_FILENAME")
    else:
        previous={}
    if action=="status":
        if not previous:
            return {"state":"UNVERIFIED"},2
        if previous.get("hashes")!=hashes:
            return {"state":"STALE"},2
        return previous,0 if previous.get("state")=="CHECKED" else 1
    results=[scan(p,item["profile"],item["expected"]) for p,item in zip(files,items)]
    require(fingerprint()==hashes,"INPUT_CHANGED")
    state="BLOCKED" if any(r["errors"] for r in results) else "REVIEW" if any(r["warnings"] for r in results) else "CHECKED"
    report=dict(format="local-research-qc-1",version=VERSION,state=state,hashes=hashes,checks=results)
    write_json(out,report)
    return report,0 if state=="CHECKED" else 1

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","status"))
    parser.add_argument("spec",type=Path)
    args=parser.parse_args()
    try:
        result,rc=run(args.spec,args.action)
        result.pop("hashes",None)
    except (OSError,ValueError,TypeError,csv.Error,OverflowError,RecursionError) as err:
        detail=str(err) if type(err)==ValueError and str(err).replace("_","").isupper() and len(str(err))<50 else type(err).__name__
        result,rc={"state":"UNVERIFIED","error":detail},2
    print(json.dumps(result,ensure_ascii=True))
    return rc

if __name__=="__main__":
    sys.exit(main())
