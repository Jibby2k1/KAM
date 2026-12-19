"""Reconstruct margin energy and convert between spline and ReLU readers."""
import itertools,csv
import numpy as np
q,r=np.linalg.qr(np.random.default_rng(69015).normal(size=(8,8)))
q*=np.sign(r.diagonal())
cube=np.array(list(itertools.product((-1.,1.),repeat=8)))
X=np.column_stack((cube,np.ones(256)))
U=cube[:,0]*cube[:,1]
rows=list(csv.DictReader(open('geometry.csv')))
assert len(rows)==2688
peak=change=0.
for v,r,s in itertools.product(['visible','rotated'],['skew','even'],range(7311,7317)):
 data=np.load(f'fits/{v}-{s}-{r}.npz')
 frozen=data['theta']
 def F(x,w,m):
  z=x@w[:72].reshape(9,8)
  a=w[72:80];b=np.tanh(w[80:])
  f={'D':z,'S':abs(z),'R':np.maximum(z,0),'B':np.roll(z,-1,axis=1)*z}[m]
  base=z@a+f@b
  if m=='S':
   alt=(2*z)@((a-b)/2)+np.maximum(2*z,0)@b
  elif m=='R':alt=z@(a+b/2)+abs(z)@(b/2)
  else:alt=base
  return base/np.sqrt(8),np.max(abs(base-alt))
 for rec in rows:
  if (rec['version'],rec['regime'],int(rec['seed']))!=(v,r,s):continue
  m,c=rec['arm']
  w=frozen[list(data['steps']).index(int(rec['step'])),4*'DSRB'.index(m)+'OKGJ'.index(c)]
  def inp(sign):
   z=X.copy()
   z[:,1:8]*=sign
   if v=='rotated':z[:,:8]=z[:,:8]@q
   return z
  g,c1=F(inp(1),w,m)
  gp,c2=F(inp(-1),w,m)
  d=g-gp
  diff=abs((d@U)**2/(256*(d@d))-float(rec['AB_fraction']))
  peak=max(peak,diff);change=max(change,c1,c2)
assert peak<1e-12 and change<1e-11
print('Reconstructed all 2688 full-cube AB energy shares. Peak difference',peak)
print('Converted each fitted S/R margin to the alternate activation. Peak unnormalized drift',change)
