from scale import *
t.manual_seed(101)
g=t.randn(32,3,1,150);c=t.rand_like(g)
for j in range(1024):
 for arm,k in zip(arms,[-500,128,640]):
  assert active(arm,j)==(k<=j<k+128)
  if not active(arm,j):assert t.equal(route(g,c,arm,j),g)
for j in range(128):
 a=route(g,c,'early',128+j)
 assert t.equal(a,route(g,c,'late',640+j))
 assert not t.equal(a,g)
print('Switches and offsets verified')
