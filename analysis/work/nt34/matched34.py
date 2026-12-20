"""Post hoc matched 12-epoch time validation controls. Never used for choosing the historical training length."""
from learn34 import *
from cal34 import fold,save
if __name__=='__main__':
 setup()
 with np.load(N/'main_Long.npz') as u:assert int(u['chosen'])==12
 epochs.L=N/'matched12';epochs.L.mkdir(exist_ok=True)
 epochs.epochs=[12]
 for label,arm in [('Perm12','PermDecay'),('Std12','GRU')]:
  f=N/('main_'+label+'.npz')
  if not f.exists():
   print(epochs.one(('main',tr,te,arm)),flush=True)
   shutil.copyfile(epochs.L/f'main_{arm}.npz',f)
 a,p,t,s=fold('main',tr,te,['Perm12','Std12'])
 save(a[:-1],'matched12_late');save(s,'matched12_seeds')
 np.savez(P/'matched12.npz',**{k:v for k,v in p.items() if k!='Simple'})
