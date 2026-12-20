"""Streaming subset cache. No raw case output. Run from the study root in a fresh directory."""
from db import *
import gzip,csv,time
c=start()
T=time.time()
def save(alias,file,projection,tail='',where='true'):
 out=P/(alias+'.parquet')
 if out.exists():
  if os.environ.get('RESUME_CLEAN')=='1':return
  raise FileExistsError('Start with an empty private folder or explicitly resume an unchanged extract.')
 f=src/(file+'.csv.gz')
 with gzip.open(f,'rt',encoding='utf8') as g:h=next(csv.reader(g))
 ty={n: ('INTEGER' if n in ['subject_id','hadm_id','stay_id','itemid','specimen_id','anchor_age','anchor_year','hospital_expire_flag'] else 'TIMESTAMP' if n in ('admittime','dischtime','deathtime','charttime','starttime','endtime','intime','outtime','storetime') else 'DOUBLE' if n in ('valuenum','rate','amount') else 'VARCHAR') for n in h}
 q=f"""select {projection} from read_csv('{f.as_posix()}',header=true,columns={ty},auto_detect=false,delim=',',quote='"',escape='"',buffer_size=16777216,max_line_size=2097152,parallel=false) a {tail} where {where}"""
 tmp=out.with_suffix('.partial')
 print('scanning',file,flush=True)
 c.execute(f"copy ({q}) to '{tmp.as_posix()}'(format parquet,compression zstd,row_group_size 65536)")
 tmp.replace(out)
 c.execute(f"create view {alias} as from '{out.as_posix()}'")
 print(alias,c.execute(f'select count(*) from {alias}').fetchone()[0],round(time.time()-T),flush=True)
c.execute(f"""create view di as from read_csv_auto('{src.as_posix()}/icu/d_items.csv.gz',header=true)""")
c.execute("set disabled_optimizers='join_order,build_side_probe_side'")
save('stays','icu/icustays','subject_id,hadm_id,stay_id,first_careunit,intime,outtime')
save('pat','hosp/patients','subject_id,gender,anchor_age,anchor_year,anchor_year_group')
save('adm','hosp/admissions','subject_id,hadm_id,admittime,dischtime,deathtime,hospital_expire_flag')
save('labs31','hosp/labevents','a.subject_id,a.hadm_id,s.stay_id,itemid,charttime,storetime,valuenum,valueuom,specimen_id,case when itemid=52033 then value end as specimen',
'join stays s on s.subject_id=a.subject_id and a.charttime between s.intime-interval 365 day and s.intime+interval 24 hour',
"""(itemid in (50912,52546) or (itemid in (52033,50813,50816,50818,50820,50821,50862,50868,50882,50885,50902,50931,50971,50983,51006,51221,51222,51237,51265,51274,51275,51277,51279,51301,53085,52500,53089,52535,52569,52442,53154,52921,52923,53189,52610,52623,52647,51300) and charttime between s.intime-interval 24 hour and s.intime+interval 6 hour)) and (valuenum is not null or itemid=52033)""")
save('vitals','icu/chartevents','a.stay_id,a.subject_id,a.hadm_id,a.itemid,a.charttime,a.storetime,valuenum,valueuom',
'join stays s on s.stay_id=a.stay_id',
"""itemid in (220045,220050,220051,220052,220179,220180,220181,220210,224690,220277,223761,223762,223835,220739,223900,223901,226512,226730,224639,226707,226531,224154,227290,226457,226499,230085) and charttime between s.intime-interval 24 hour and s.intime+interval 24 hour and (charttime<=s.intime+interval 6 hour or itemid in(224154,227290,226457,226499,230085))""")
save('proced','icu/procedureevents','stay_id,hadm_id,subject_id,itemid,starttime,endtime,storetime,statusdescription',where='itemid in(225441,225802,225803,225805,225809,225955,225792,225794,224385,225436)')
save('infus','icu/inputevents','stay_id,hadm_id,subject_id,itemid,starttime,endtime,storetime,amount,rate,rateuom,statusdescription',where="""itemid in (220861,220862,220863,220864,220995,221211,221289,221653,221662,221749,221794,221906,222315,227533,228340,229617,229630,229631,229632,227525,227536,230044) or itemid in (select itemid from di where lower(category) like '%antibiotic%')""")
save('cult','hosp/microbiologyevents','subject_id,hadm_id,charttime,chartdate,spec_type_desc,micro_specimen_id',where="hadm_id is not null and spec_type_desc not ilike '%SCREEN%' and spec_type_desc not ilike '%SURVEIL%'")
save('abx','hosp/emar','subject_id,hadm_id,charttime,storetime,event_txt,medication',where="""hadm_id is not null and regexp_matches(lower(medication),'cef|ceph|cillin|penicillin|piperacil|tazobactam|meropenem|imipenem|ertapenem|doripenem|vancomycin|daptomycin|linezolid|clindamycin|metronidazole|flagyl|aztreonam|tobramycin|amikacin|gentamicin|doxycycline|tigecycline|tetracycline|azithromycin|clarithromycin|erythromycin|floxacin|sulfamethoxazole|trimethoprim|bactrim|zosyn|unasyn|augmentin|keflex|rocephin|nafcillin|rifampin|rifampicin|colistin|polymyxin|minocycline|an[cz]ef|cipro|levaquin|invanz|vancocin') and not regexp_matches(lower(medication),'topical|cream|ophth|otic |ointment|lock |eye |ear |allergy|inhal|vaginal|irrigation|oral rinse|mouthwash|cefoxitin skin|test dose|beads|gel |cement|vanco.*(oral|po |capsule)')""")
save('dx','hosp/diagnoses_icd','subject_id,hadm_id,icd_code,icd_version',where="regexp_matches(icd_code,'^(I1|I50|E1[0-3]|K7|N18|Z99|V45|V56|40[1-5]|428|250|585|571)')")
save('omr','hosp/omr','subject_id,chartdate::date as dt,result_name,try_cast(result_value as double) as val',where="result_name ilike 'BMI%'")
save('uvol31','icu/outputevents','stay_id,itemid,charttime,storetime,try_cast(value as double) as vol',where='itemid in (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489)')
c.close()
