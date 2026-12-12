from pathlib import Path
import json,numpy as np,math,sys
from collections import Counter
def cls(b):
 if 97<=b<=122:return 0 if b in b'aeiou' else 1
 if 65<=b<=90:return 2
 if 48<=b<=57:return 3
 for i,s in enumerate([b' ',b'\t\n\r',b'.,',b';:',b'!?',b'()[]{}',b'\'"',b'-_',b'/\\',b'@#$%&*+='],4):
  if b in s:return i
 return 14 if b<128 else 15
def features(p,ix):
 # Modal byte ties resolved by lowest numeric byte.
 cnt=Counter(p[j] for j in ix)
 mode=min(cnt,key=lambda b:(-cnt[b],b))
 r=len(p); n=len(ix); probs=[v/n for v in cnt.values()]
 a=[cls(b) for b in p[-4:]+bytes([mode])]
 f=[math.log(n),math.log(len(cnt)),max(probs),sum(v*v for v in probs),-sum(v*math.log(v) for v in probs),math.log(r),math.log(r-ix[-1]),math.log(r-ix[0]),(r-ix[-1])/r, p[-1]==mode,p[-1]==32,mode==32,n==1,len(cnt)==1]
 return a+f+[mode]
def tape(k,n):
 return np.load(k+'brown.npz' if n=='brown' else '../xbyte-neural-v1/'+k+n+'.npz')
def prep(k,n):
 x=tape(k,n)
 vocab=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 v=[bytes(ord(c)-256 for c in s) for s,i in sorted(vocab.items(),key=lambda kv:kv[1]) if i>=2]
 rows=[]
 for i,(row,start) in enumerate(zip(x['x'].tolist(),x['start'])):
  pieces=[v[j] for j in row if j>=0]
  raw=b''.join(pieces);pos=0;seen={}
  for j,tok in enumerate(pieces[:-1]):
   for _ in tok:
    if pos>=4:seen.setdefault(raw[pos-4:pos],[]).append(pos)
    pos+=1
   if j+1<start:continue
   p=raw[:pos];ix=seen.get(p[-4:])
   if not ix:continue
   f=features(p,ix)
   y=pieces[j+1][0];vote=sum(p[h]==y for h in ix)/len(ix)
   if i%37==0:
    assert ix==[h for h in range(4,pos) if p[h-4:h]==p[-4:]]
    assert f==features((p+b'other')[:pos],ix)
   rows.append([i,j,vote]+f)
 a=np.array(rows)
 assert a.shape[1]==23
 np.savez_compressed(k+n+'features.npz',a=a)
 print(k,n,len(a),flush=True)
if __name__=='__main__':
 for n in ('fineweb','c4','brown'):prep(sys.argv[1],n)
