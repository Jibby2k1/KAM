"""Exploratory development-only interventions with the selected H head fixed."""
from learn import *
rows=[]
for model in ('dot','radial'):
 for seed in range(46101,46110):
  name=f'{model}-{seed}-C.npz'
  with np.load('selected/'+name) as f,np.load('receipts/'+name) as d:
   val=[d[f'prefix{i}'][3*len(d[f'prefix{i}'])//4:] for i in range(5)]
   ids=np.repeat(np.arange(5),list(map(len,val)))
   data=np.vstack(val)
   x,g=get(data)
   x=((x-f['mean'])/f['scale']).clip(-6,6)
   w=f['H']
   base=w[0]+x[:,:2]@w[1:3]
   hidden=x[:,2:]@w[3:]
   means=np.array([hidden[ids==i].mean() for i in range(5)])[ids]
   R=np.var(means)/np.var(hidden)
   np.testing.assert_allclose(np.var(hidden),np.var(means)+np.var(hidden-means),atol=1e-10)
   rng=np.random.default_rng(48957)
   index=np.arange(len(data))
   within=[];across=[]
   for j in range(256):
    # Use the same distribution of offsets. Avoid self by a random nonzero cyclic shift after permuting indices.
    def swap(ix):
     p=rng.permutation(ix)
     k=rng.integers(1,len(ix))
     return np.roll(p,k)[np.argsort(p)]
    r=np.concatenate([swap(index[ids==i]) for i in range(5)])
    q=swap(index)
    assert np.all(ids[r]==ids) and np.all(r!=index) and np.all(q!=index)
    within.append(gain(base+hidden[r],g));across.append(gain(base+hidden[q],g))
   out=dict(full=gain(base+hidden,g),E=gain(f['E'][0]+x[:,:2]@f['E'][1:],g),within=np.mean(within,0),pooled=np.mean(across,0),mean=gain(base+means,g),residual=gain(base+hidden-means+hidden.mean(),g))
   for j,key in enumerate(['wire','reviews','xsum','arxiv','c4','all']):
    subset=ids==j if j<5 else ids>=0
    rate=lambda a:a[subset].sum()/data[subset,196].sum()*1000/np.log(2)
    rows.append(dict(model=model,seed=seed,source=key,between=R,**{k:rate(v) for k,v in out.items()}))
with open('probe.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for m in ('dot','radial'):
 a=[r for r in rows if r['model']==m and r['source']=='all']
 print(m,{k:round(np.mean([r[k] for r in a]),5) for k in ['between',*out]})
