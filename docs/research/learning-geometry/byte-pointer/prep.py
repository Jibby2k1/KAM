import numpy as np,json,sys
from pathlib import Path
from tokenizers import Tokenizer
def vocab(f):
 v=json.load(open(f))['model']['vocab']
 return [bytes(ord(c)-256 for c in s) for s,i in sorted(v.items(),key=lambda kv:kv[1]) if i>=2]
w=vocab('word.json')
def build(k):
 x=np.load('joss.npy');tok=Tokenizer.from_file('stream.json')
 rows=[]
 for row in x.tolist():
  segments=[]
  for y in (row[:65],row[65:]):
   raw=b''.join(w[j] for j in y)
   z=y if k=='W' else [j-2 for j in tok.encode(''.join(chr(b+256) for b in raw)).ids]
   segments.append((z,len(raw)))
  rows.append(segments)
 a=np.full((len(rows),max(len(p)+len(q) for (p,_),(q,_) in rows)),-1,np.int16)
 for i,((p,_),(q,_)) in enumerate(rows):a[i,:len(p)+len(q)]=p+q
 assert a.shape[1]<=178
 np.savez(k+'joss.npz',x=a,start=np.array([len(p) for (p,_),_ in rows]),size=np.array([[u,v] for (_,u),(_,v) in rows]),length=(a>=0).sum(1))
def votes(k):
 build(k)
 v=w if k=='W' else vocab('stream.json')
 for n in ['fit','fineweb','c4','arxiv','pubmed','joss']:
  f=Path(k+n+'.npz') if n=='joss' else Path('../xbyte-neural-v1')/(k+n+'.npz')
  x=np.load(f)['x']
  out=np.zeros((len(x),x.shape[1]-1,3),dtype=np.float32)
  for i,row in enumerate(x.tolist()):
   tokens=[v[j] for j in row if j>=0]
   raw=b''.join(tokens)
   if n=='joss':assert raw==b''.join(w[j] for j in joss[i])
   seen={}; pos=0
   for j,z in enumerate(tokens[:-1]):
    for _ in z:
     if pos>=4:seen.setdefault(raw[pos-4:pos],[]).append(pos)
     pos+=1
    ix=seen.get(raw[pos-4:pos]) if pos>=4 else None
    if ix:
     y=raw[pos]
     out[i,j]=[1,sum(raw[h]==y for h in ix)/len(ix),sum(raw[(h+pos//2)%pos]==y for h in ix)/len(ix)]
    if i%199==0:
     s=raw[:pos];hits=[h for h in range(4,pos) if s[h-4:h]==s[-4:]]
     assert hits==(ix or [])
     if hits:
      assert abs(out[i,j,2]-sum(s[(h+pos//2)%pos]==tokens[j+1][0] for h in hits)/len(hits))<1e-6
  np.savez_compressed(k+n+'vote.npz',v=out)
  print(k,n,int(out[:,:,0].sum()),flush=True)
joss=np.load('joss.npy')
votes(sys.argv[1])
