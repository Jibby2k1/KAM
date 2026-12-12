from pathlib import Path
import json,numpy as np
import model,lookup,prefix
out=Path('../../results/xcounttransfer-union-v1')
out.mkdir()
z=np.load('test.npz')
x=z['x'].astype('int64'); g=z['g']
assert x.shape==(635,129) and len(np.unique(g))==27
v=lookup.fields(x)[:,64:,:][:,:,[0,1,2,4]]
np.testing.assert_array_equal(v,np.asarray(list(map(prefix.check_votes,x.tolist())),np.float32))
C,L,R,h=v.astype(float).transpose(2,0,1)
a=np.where(h>1,.30,.08*(h==1))
tables=model.decode(Path('two1.wb').read_bytes())
assert len(tables)==3
p=model.probability(tables,x[:,63:127],x[:,64:128],x[:,65:])
q=np.stack([p]+[(1-a)*p+a*vote for vote in [C,(C+L)/2,(C+R)/2]],axis=-1)
assert np.all((q>0)&(q<=1))
loss=-np.log(q)
np.testing.assert_allclose(loss[:,:,0].sum(1),model.score(tables,x),atol=1e-12,rtol=0)
n=np.bincount(g)*64
mat=np.stack([loss[g==k].sum((0,1)) for k in range(len(n))])
np.savez(out/'clusters.npz',n=n,sums=mat,columns=list('BCMS'))
avg=mat.sum(0)/n.sum()
idx=np.random.default_rng(83021).integers(len(n),size=(48000,len(n)))
draw=mat[idx].sum(1)/n[idx].sum(1)[:,None]
d=dict(windows=len(x),tokens=int(n.sum()),families=len(n),scores={k:dict(nll=m,ppl=np.exp(m)) for k,m in zip('BCMS',avg)},savings={})
for i in (0,1,3):
 lo,hi=np.quantile(draw[:,i]-draw[:,2],[.025/3,1-.025/3],method='linear')
 d['savings']['BCMS'[i]+'M']=dict(mean=avg[i]-avg[2],adjusted=[lo,hi],decision='pass' if lo>.001 else 'harm' if hi<-.001 else 'unresolved')
d['pass']=all(v['decision']=='pass' for v in d['savings'].values())
(out/'aggregate.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
print('All prefix fields verified',d)
