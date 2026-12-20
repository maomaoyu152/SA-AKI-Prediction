"""Targeted S9c post hoc temporal sensitivity. No treatment-derived features."""
from fit_c import *
d=fold33.load();y=d.y.to_numpy()
tr=np.flatnonzero(d.era=="dev");te=np.flatnonzero(d.era=="test")
def save9(a,n):save(a,n)
def run():
 x,feat=trees.space(d)['Dynamic']
 keep=np.array(['_m_' not in k for k in feat])
 feat=np.asarray(feat)[keep].tolist();x=x[:,keep]
 assert len(feat)==298 and len(set(feat))==298
 lab=np.full(len(y),np.nan);lab[tr]=y[tr]
 name='NoTxDynamic'
 if not (P/f'tree_main_{name}.npz').exists():
  _,row=trees.task('main',name,x,feat,lab,tr,te)
  save9([row],'no_tx_choice')
 with np.load(P/f'tree_main_{name}.npz') as z0:assert np.allclose(z0['pred'],trees.replay(trees.ROOT/f'main_{name}','final',x,feat,te))
 neural.setup()
 # Slice channels before design, using the same named no-treatment rule as the static ablation.
 z=neural.z;ids=neural.nw.columns(z,'no_tx')
 z.x=z.x[:,:,ids];z.counts=z.counts[:,:,ids];z.first=z.first[:,ids];z.names=[z.names[i] for i in ids]
 assert len(ids)==29 and not any(k.startswith('m_') for k in z.names)
 neural.kinds['NoTxDecay']='decay'
 if not (P/'epochs/main_NoTxDecay.npz').exists():
  print(epochs.one(('main',tr,te,'NoTxDecay')),flush=True)
if __name__=='__main__':run()
