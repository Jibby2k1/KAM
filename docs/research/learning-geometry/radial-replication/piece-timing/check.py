from train import *
t.set_num_threads(1)
from pieces import sources
t.set_num_threads(1)
for name,a in sources():
 l=t.as_tensor(np.load(name+'-controls.npy')).transpose(0,1)
 x=t.tensor(a[-len(l):,:-1],dtype=t.long)
 old=t.as_tensor(np.load('../xpiececause-v1/'+name+'-span.npy'),dtype=t.long)
 assert t.equal(l[:,0].long()*2,old.clamp_max(2))
 assert t.equal(l[:,3,1:],l[:,0,:-1])
 for arm in ['dot','radial']:
  m=make(192,arm,31501,'cpu')
  for c in range(5):
   u=x[:4]
   e=m.embed(u)
   expected=t.where(l[:4,c,:,None],(e+t.roll(e,(1,38),(1,2)))/math.sqrt(2),e)
   t.testing.assert_close(pooled(m,u,l[:4,c].long()*2,5),m.vocab(m.body(expected+m.pos[:150])))
 print(name,'verified input, trigger and lag')
for arm in ['dot','radial']:
 m=make(192,arm,31501,'cpu')
 for c in range(5):
  full=t.tensor(a[:67],dtype=t.long)
  result=evaluate(m,(full,l[:67]),c)
  assert result.shape==(67,150,2)
  z=pooled(m,full[:,:-1],l[:67,c].long()*2,5)
  np.testing.assert_allclose(result[...,0],-z.log_softmax(-1).gather(-1,full[:,1:,None]).squeeze(-1).detach().numpy(),atol=1e-5)
  np.testing.assert_array_equal(result[...,1],(z.argmax(-1)==full[:,1:]).numpy())
 print(arm,'all five evaluation masks checked including partial batch')
