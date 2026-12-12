from scale import *
t.manual_seed(91)
g=t.randn(32,3,1,150);c=t.rand_like(g)
for arm,interval in zip(arms,[range(0),range(1024),range(128),range(384,512),range(896,1024),range(128,1024)]):
 for j in range(1024):
  assert active(arm,j)==(j in interval)
  y=route(g,c,arm,j)
  assert t.equal(y,route(g,c,'sign' if j in interval else 'radial',j))
print('6144 switches verified')
