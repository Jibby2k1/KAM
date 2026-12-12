from tokenizers import Tokenizer
import numpy as np,re,json
from pathlib import Path
root=Path('../xbyte-neural-v1')
tok=Tokenizer.from_file(str(root/'stream.json'))
v=json.load(open(root/'stream.json'))['model']['vocab']
seq=[bytes(ord(c)-256 for c in s) for s,i in sorted(v.items(),key=lambda x:x[1]) if i>=2]
ix={w:i for i,w in enumerate(seq)}
alt={}
for i,w in enumerate(seq):
 if not w.isalpha():continue
 for j in range(1,len(w)):
  if w[:-j] in ix and w[-j:]+b' ' in ix:
   alt[i]=ix[w[:-j]],ix[w[-j:]+b' '];break
def enc(data):
 a=[i-2 for part in re.findall(rb'\s+|\S+',data) for i in tok.encode(''.join(chr(256+b) for b in part)).ids]
 b=a.copy()
 for k in range(1,len(a)):
  if a[k]==ix[b' '] and a[k-1] in alt:b[k-1:k+1]=alt[a[k-1]]
 for u in [a,b]:assert b''.join(seq[i] for i in u)==data
 return np.array([a,b])
rng=np.random.default_rng(91287)
seen=set()
for n in ['fit','fineweb','c4','arxiv','pubmed']:
 a=np.load(root/f'S{n}.npz')
 b=np.load('../xbyte-shift-v1/M'+n+'.npz')
 N=len(a['x'])
 cut=rng.integers(64,129,size=N)
 x=np.zeros((2,N,128),np.int16);u=[];label=[];change=[];ys=[]
 raw=set()
 for i,row in enumerate(a['x']):
  data=b''.join(seq[j] for j in row if j>=0)
  assert data==b''.join(seq[j] for j in b['x'][i] if j>=0)
  raw.add(data)
  k=cut[i]
  z=enc(data[:k]);after=enc(data[:k+1])
  l=z.shape[1];x[:,i,:l]=z;u.append(l)
  change.append([not np.array_equal(p,q[:l]) for p,q in zip(z,after)])
  y=enc(data[k:])[:,0]
  assert all(seq[j][0]==data[k] for j in y)
  label.append(y);ys.append(data[k])
 print(n,N,len(raw),len(raw&seen),np.mean(change,0),flush=True)
 assert not raw&seen
 seen.update(raw)
 np.savez(n+'.npz',x=x,u=u,label=np.array(label).T,change=np.array(change).T,y=ys,cut=cut)
