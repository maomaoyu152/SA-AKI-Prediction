from db import *
from mapping import ABX
c=start()
for q in Path('code/eligibility.sql').read_text().replace('$ABX',str(ABX)).split(';'):
 if not q.strip():continue
 print(q.strip().split(' as ')[0][:70],flush=True)
 c.execute(q)
for v in 's hx bmi0 meds susp candidate organs seps'.split():
 print(v,c.execute('select count(*) from '+v).fetchone()[0])
 c.execute(f"copy {v} to 'private/{v}.parquet' (format parquet)")
c.close()
