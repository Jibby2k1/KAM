"""Shared within-window permutation for the two training interventions."""
import numpy as np,hashlib
orders=((47001,47002),(49211,49212),(49213,49214),(49215,49216))
def digest(a):
 return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()
def relative(order):
 rng=np.random.Generator(np.random.PCG64([49301,order]))
 while True:
  p=rng.permutation(384)
  if (p!=np.arange(384)).all():return p
def schedule(order,arm):
 assert order in range(4) and arm in ('I','E','L')
 x=np.stack([np.random.default_rng(seed).permutation(32768) for seed in orders[order]]).reshape(2048,32)
 p=relative(order)
 y=x.copy()
 changed=np.zeros(2048,bool)
 if arm!='I':
  offset={'E':128,'L':640}[arm]
  changed[offset:offset+384]=True
  y[changed]=x[offset+p]
 assert np.array_equal((y!=x).all(1),changed)
 assert np.array_equal(y[~changed],x[~changed])
 for e in y.reshape(2,-1):assert np.array_equal(np.sort(e),np.arange(32768))
 hashes=[digest(e) for e in y.reshape(2,-1)]
 return y,hashes,digest(p)
if __name__=='__main__':
 from pathlib import Path
 for order in range(4):
  c,h,f=schedule(order,'I')
  early,eh,ef=schedule(order,'E')
  late,lh,lf=schedule(order,'L')
  assert f==ef==lf and h[1]==eh[1]==lh[1]
  assert len({h[0],eh[0],lh[0]})==3
  for i in range(12):
   arch=['dot','radial'][i%2]
   with np.load(Path('../xpieceordercross-v1/receipts')/f'{arch}-{49201+i//2}-{order}-L.npz') as r:
    assert list(r['epochs'])==h
  print(order,f,*[digest(x) for x in [c,early,late]])
