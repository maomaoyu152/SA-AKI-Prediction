"""ED Pyxis release 2.2, supporting dispensation only. No inference of actual administration."""
from pathlib import Path
from datetime import datetime
from collections import Counter
from zipfile import ZipFile
import ast, csv, io, gzip, os, re, shutil
import pyarrow as pa
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parent
ED=Path(os.environ['MIMIC_ED_ZIP'])
V33=Path(os.environ.get("V33_WORK",str(Path(__file__).resolve().parents[2]/'legacy')))
OUT=BASE/"private"/"ed.parquet"
META=BASE/"edmeta.csv"

def stream(z,table):
    src=f"mimic-iv-ed-2.2/ed/{table}.csv.gz"
    with z.open(src) as comp,gzip.open(comp,'rt',encoding='utf-8-sig',newline="") as f:
        yield from csv.reader(f)

def run():
    if shutil.disk_usage(BASE).free<1024**3:
        raise RuntimeError("Need at least 1 GiB free for ED extraction")
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists() or META.exists():
        raise FileExistsError('Use an empty destination')
    mapping=ast.parse((V33/'v33'/'drug33.py').read_text(encoding='utf-8-sig'))
    rules={k.id:ast.literal_eval(t.value) for t in mapping.body if isinstance(t,ast.Assign) for k in t.targets if isinstance(k,ast.Name) and k.id in ('NAMES','BAD','BAD2')}
    pos=re.compile(rules['NAMES'])
    # Exclude visible local formulations, ambiguous names and testing. Some Pyxis names lack route.
    neg=re.compile('|'.join([rules['BAD'],rules['BAD2'],r'drop|ophth|opht|otic|nebuli|inhale|irrig|solution.*oral.*van|vanc.*oral|oral.*vanc|vanc.*caps|gel|cream|elixir.*van|graded challenge|placebo|liposomal.*inhal|ear\b|eye\b|gatifloxacin|^ofloxacin$|desensiti|clindamycin solution|susp.*oral.*vanc|ciprodex|prophyla|skin test|allerg|bacitracin|lozenge|mouth|vaginal|rectal|flush|ointment|otic sol|troche|bladder|catheter|^tobradex|dexamethasone|otic\W|^cipro\s*hc|cefoxitin skin|neomycin|enema|intravitreal']))
    d={};stats=Counter();disp=set();events=set()
    with ZipFile(ED) as z:
        stays=stream(z,"edstays")
        assert next(stays)[:5]==['subject_id','hadm_id','stay_id','intime','outtime']
        for a,b,i,start,end,*other in stays:
            stats['ed_stays']+=1
            if not (a and b and i and start and end and end>=start):continue
            assert i not in d
            d[i]=(a,b,start,end)
        stats['linked_stays']=len(d)
        meds=stream(z,"pyxis")
        assert next(meds)==['subject_id','stay_id','charttime','med_rn','name','gsn_rn','gsn']
        for a,i,t,n,name,_,_ in meds:
            stats['pyxis_rows']+=1
            if i not in d:continue
            uid,b,start,end=d[i]
            if uid!=a:stats['subject_conflicts']+=1;continue
            if not (n and t and start<=t<=end):continue
            stats['linked_timed_rows']+=1
            name=name.strip().lower()
            if not pos.search(name):continue
            stats['abx_rows_screen']+=1
            if neg.search(name):continue
            stats['abx_rows_after_name_exclusions']+=1
            disp.add((i,t,n))
            events.add((int(a),int(b),datetime.fromisoformat(t)))
    stats['unique_dispensing_keys']=len(disp)
    stats['ed_stays_with_dispensing']=len({i for i,t,n in disp})
    stats['unique_subjects']=len({a for a,b,t in events})
    stats['unique_admissions']=len({(a,b) for a,b,t in events})
    stats['unique_subject_admission_time']=len(events)
    assert stats['subject_conflicts']==0 and 0<len(events)<=len(disp)<=stats['abx_rows_after_name_exclusions']
    x,y,t=zip(*sorted(events))
    tab=pa.Table.from_arrays([pa.array(x,pa.int64()),pa.array(y,pa.int64()),pa.array(t,pa.timestamp('us'))],names=['subject_id','hadm_id','tm'])
    pq.write_table(tab,OUT,compression='zstd')
    assert pq.ParquetFile(OUT).metadata.num_rows==len(events)
    with META.open('w',encoding='utf-8-sig',newline='') as g:
        w=csv.writer(g);w.writerow(['metric','count']);w.writerows(stats.items())
    print(dict(stats))
if __name__=='__main__':run()
