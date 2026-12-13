from gradient import *
from train import make
from independent import locate
from context import states as ref
t.set_num_threads(1)
with np.load(locate('views.npz')) as f:
 flags,width=[t.tensor(f[k]) for k in ['table','width']]
rare=t.tensor(np.load(locate('freq.npy'))<10)
shape=t.tensor(np.load(locate('shape.npy')))
for mtype in ['dot','radial']:
 m=make(192,mtype,46101,'cpu')
 m.flag=t.nn.Parameter(t.randn(192))
 for key in ['wire','reviews','xsum','arxiv','c4']:
  w=t.tensor(np.load(locate(key+'.npy')),dtype=t.long)
  x=masks(w[:,:150],flags)
  original=t.tensor(np.load(locate(key+'-span.npy'))>1)
  assert t.equal(x,original),(key,(x!=original).sum())
  u=w[:8];h,y=states(m,u,flags)
  rr=ref(m,u,(flags,width,rare,shape),1.)
  t.testing.assert_close(h[:,:,:192],rr[2].view(8,150,192)[:,15::19].double())
  assert t.equal(rare[y],rr[1].view(8,150)[:,15::19])
  W=t.cat([m.vocab.weight,m.vocab.bias[:,None]],1).double()
  z=h@W.T
  t.testing.assert_close(z,m.vocab(h[:,:,:192].float()).double(),rtol=1e-5,atol=2e-6)
print('Both geometries matched all archived source masks and sampled state, target and vocabulary checks')
