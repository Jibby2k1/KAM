from scale import *
t.set_num_threads(1)
a=make(192,'radial',23,'cpu')
x=t.randint(0,2046,(4,151));x[:,::4]=32
s,g=evaluate(a,x)
assert s.shape==(4,6,4,3)
assert abs(s[:,0]-s[:,5]).max()<1e-5
for h in a.body[:2]:h.arm='dot'
r,_=evaluate(a,x)
np.testing.assert_allclose(r[:,0],s[:,1],atol=1e-7)
for h in a.body[:2]:h.arm='radial'
for mode in ['off','swap','base','offset']:
 def apply(v):
  for h in a.body[:2]:h.mode=mode;h.ws=t.tensor(np.load('category.npy')<2)[v]
  return a(v)[0]
 y=x.clone();y[:,71:]=32
 t.testing.assert_close(apply(y)[:,:71],apply(x)[:,:71],rtol=0,atol=0)
print('Causal edits, offset and dot equivalence passed')
