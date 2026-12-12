from analyze import *
# Sum marginal improvements by subset size instead of enumerating orders.
def independent(z):
 def one(a,b,c,d,e,f,g,i):
  return ((z[a]-z[b])*2+(z[c]-z[d])+(z[e]-z[f])+(z[g]-z[i])*2)/6
 return np.stack([one(6,2,7,3,8,4,9,5),one(4,2,5,3,8,6,9,7),one(3,2,5,4,7,6,9,8)],-1)
z=np.moveaxis(v[...,0],3,0)
u=independent(z)
np.testing.assert_allclose(u.sum(-1),z[9]-z[2],atol=1e-9)
np.testing.assert_allclose(u.sum(-3)/4800,phi,atol=1e-10)
print('Independent subset weights reproduced all block and event contributions.')
print('| Decoder | Source | Event | Targets | Total | Training | History | Present |')
print('|---|---|---|---:|---:|---:|---:|---:|')
for h,arm in enumerate(arms):
 for k,p in enumerate(panels):
  for i,name in enumerate(['Both off','Turns off','Turns on','Both on']):
   count=n[k,i].sum()
   b=u[h,:,k,i].mean(0).sum(0)/count
   print(f'| {arm} | {p} | {name} | {count:,} | {b.sum():+.5f} | {b[0]:+.5f} | {b[1]:+.5f} | {b[2]:+.5f} |')
