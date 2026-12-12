import numpy as np,json,re,functools,collections
def raw(s):return bytes(ord(c)-256 for c in s)
model=json.load(open('../xbyte-neural-v1/stream.json'))['model']
v={raw(k):j-2 for k,j in model['vocab'].items() if j>=2}
seq={j:s for s,j in v.items()}
rank={(raw(a),raw(b)):i for i,(a,b) in enumerate(model['merges'])}
@functools.lru_cache(None)
def split(s):
 parts=[bytes([c]) for c in s]
 while len(parts)>1:
  i,j=min((rank.get(p,10000),j) for j,p in enumerate(zip(parts,parts[1:])))
  if i==10000:break
  parts[j:j+2]=[parts[j]+parts[j+1]]
 return tuple(parts)
def encode(s):
 a=[w for chunk in re.findall(rb'\s+|\S+',s) for w in split(chunk)]
 b=a.copy()
 for j in range(len(a)-1):
  w=a[j]
  if a[j+1]==b' ' and w.isalpha():
   for k in reversed(range(1,len(w))):
    if w[:k] in v and w[k:]+b' ' in v:
     b[j:j+2]=[w[:k],w[k:]+b' '];break
 return [[v[g] for g in p] for p in [a,b]]
import string
def normalize(s,kind):
 if kind=='original':return s
 if kind=='placebo':
  return re.sub(rb'(?<=\S) ([,.])(?= )',rb'\1 ',s)
 punct={'both':rb'[,.]','comma':rb',','period':rb'\.'}[kind[1:]]
 return re.sub(rb'(?<=\S) ?('+punct+rb')(?= )',(b' ' if kind[0]=='+' else b'')+rb'\1',s)
views=[('original','original'),('-both','-both'),('+both','+both'),('-both','original'),('+both','original'),('original','-both'),('original','+both'),('-comma','-comma'),('+comma','+comma'),('-period','-period'),('+period','+period'),('placebo','placebo')]
def decode(row):return b''.join(seq[j] for j in row if j>=0)
def build(name):
 d=np.load('../xbyte-neural-v1/S'+name+'.npz')
 b=np.load('../xbyte-shift-v1/M'+name+'.npz')['x'][768:]
 x=np.full((len(views),2,len(b),178),-1,np.int16)
 starts=np.zeros((len(views),len(b)),np.int16)
 scores=np.zeros_like(starts);clipped=0; sizes=d['size'][768:]
 for i,row in enumerate(d['x'][768:]):
  u=d['start'][768+i]
  pre,suf=decode(row[:u]),decode(row[u:])
  assert (len(pre),len(suf))==tuple(sizes[i])
  left={};right={}
  for k,(l,r) in enumerate(views):
   if l not in left:left[l]=encode(normalize(pre,l))
   if r not in right:right[r]=encode(normalize(suf,r))
   a,c=left[l],right[r]
   j=min(len(a[0]),178-len(c[0]));assert j>0
   starts[k,i]=j;clipped+=int(j<len(a[0]));scores[k,i]=len(normalize(suf,r))
   for e in range(2):
    ids=a[e][-j:]+c[e]
    assert decode(c[e])==normalize(suf,r) and decode(c[e]).replace(b" ",b"")==suf.replace(b" ",b"")
    x[k,e,i,:len(ids)]=ids
    if not k:
     orig=[row,b[i]][e]
     assert ids==list(orig[orig>=0])
 print(name,'clipped',clipped,'scored',scores.sum(1),'min context',starts.min(),'max length',(x>=0).sum(-1).max(),'suffix bytes',sizes[:,1].sum(),flush=True)
 np.savez_compressed(name+'-edit.npz',x=x,start=starts,actual=scores,size=sizes[:,1])
if __name__=='__main__':
 for name in ['fineweb','c4','arxiv','pubmed']:build(name)
