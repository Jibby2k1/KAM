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
rng=np.random.default_rng(14110)
for n in ['c4','arxiv','pubmed']:
 a,b=[np.load(p+n+'.npz') for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
 rows=np.stack([a['x'],b['x']])
 cut=rng.integers(64,129,size=3072)
 p=np.zeros((2,3072,128),dtype=np.int16);u=[];y=[];end=[]
 for i,t in enumerate(a['start']):
  data=b''.join(seq[j] for j in rows[0,i] if j>=0)
  assert np.array_equal(enc(data[:a['size'][i,0]]),rows[:,i,:t])
  z=enc(data[:cut[i]]);l=z.shape[1]
  p[:,i,:l]=z;u.append(l);y.append(data[cut[i]])
  end.append([rows[0,i,t-1] in alt,z[0,-1] in alt])
 np.savez(n+'.npz',x=p,cut=cut,u=np.array(u),y=np.array(y),end=np.array(end))
 print(n,np.mean(np.array(y)==32),min(u),max(u))
