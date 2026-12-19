"""Post-decision reconstruction of the descriptive training curves."""
import csv,itertools,math
import numpy as np
rng=np.random.default_rng(69013)
H=192
T=rng.integers(2,size=H)
a,b=2*rng.integers(2,size=(2,H*16))-1
indices=np.random.default_rng(69010).permutation(16)[:4]
base=np.array([[1]+[2*((k>>i)&1)-1 for i in [3,2,1,0]] for k in indices])
noise=np.vstack([base,-base])[rng.integers(8,size=len(a))]
L=rng.random(len(a))
U=a*b
Q,R=np.linalg.qr(np.random.default_rng(69015).normal(size=(8,8)))
Q*=np.sign(R.diagonal())
paths=list(csv.DictReader(open('paths.csv')))
assert len(paths)==8064
peak=0.
for ver,reg,seed in itertools.product(['visible','rotated'],['skew','even'],range(7311,7317)):
 archive=np.load(f'fits/{ver}-{seed}-{reg}.npz')
 saved=archive['theta']
 for sh,r in [('high',.875),('neutral',.5),('reversed',.125)]:
  z=np.column_stack((a,b,U*np.where(L<r,1,-1),noise))
  x=np.vstack((z,z*[1,-1,-1,-1,-1,-1,-1,-1]))
  if ver=='rotated':x=x@Q
  x=np.column_stack((x,np.ones(len(x))))
  subset=[s for s in paths if (s['version'],s['regime'],int(s['seed']),s['shift'])==(ver,reg,seed,sh)]
  for s in subset:
   m,c=s['arm']
   w=saved[list(archive['steps']).index(int(s['step'])),4*'DSRB'.index(m)+'OKGJ'.index(c)]
   p=x@w[:72].reshape(9,8)
   if m=='D':f=p
   if m=='R':f=p.clip(min=0)
   if m=='S':f=np.abs(p)
   if m=='B':f=p*np.roll(p,-1,axis=1)
   g=(p@w[72:80]+f@np.tanh(w[80:]))/math.sqrt(8)
   d=U*(g[:len(U)]-g[len(U):])
   mass=.5+.5*np.tanh(d/2)
   good=.2+.6*mass
   fields=dict(nll=-np.mean(.8*np.log(good)+.2*np.log(1-good)),key=.5+.5*np.mean(np.sign(d)),correct_mass=mass.mean())
   peak=max(peak,max(abs(float(s[k])-v) for k,v in fields.items()))
assert peak<1e-11
print('Rebuilt 8064 held checkpoints. Largest absolute difference',peak)
rows=[]
for ver,reg,sh,m,t in itertools.product(['visible','rotated'],['skew','even'],['high','neutral','reversed'],['DO','SO','RO','BO'],[0,1,4,16,32,64,128]):
 group=[s for s in paths if (s['version'],s['regime'],s['shift'],s['arm'],int(s['step']))==(ver,reg,sh,m,t)]
 assert len(group)==6
 h=dict(version=ver,regime=reg,shift=sh,arm=m,step=t)
 for f in ('nll','key','correct_mass'):
  z=[float(p[f]) for p in group]
  h[f]=sum(z)/6;h[f+'_min']=min(z);h[f+'_max']=max(z)
 rows.append(h)
with open('learning.csv','x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
