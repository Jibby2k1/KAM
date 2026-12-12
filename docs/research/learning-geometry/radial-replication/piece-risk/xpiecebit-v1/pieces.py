from pathlib import Path
import numpy as np,json,re
def table():
 v=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 flags=np.zeros((2046,2),bool)
 for k,i in v.items():
  if i<2:continue
  b=bytes(ord(c)-256 for c in k)
  flags[i-2]=[bool(re.fullmatch(rb'[A-Za-z]+[ \t\r\n]*',b)),b.isalpha()]
 return flags
def lengths(x,flags):
 """Length includes current token. Zero means no pooling."""
 end,inner=flags[x].transpose(2,0,1)
 a=np.zeros(x.shape,np.int8)
 run=np.zeros(len(x),np.int8)
 for t in range(x.shape[1]):
  count=np.minimum(run+1,5)
  a[:,t]=np.where(end[:,t]&(count>=2)&(2*(count-1)<=t),count,0)
  run=np.where(inner[:,t],count,0)
 return a
def repeat(x,L):
 # Evaluation masks only. Full equality after candidate lookup.
 result=np.zeros_like(L)
 for j,row in enumerate(x.tolist()):
  seen={}
  for i,n in enumerate(L[j].tolist()):
   u=i-16
   if u>=1:
    for k in range(2,min(u+1,5)+1):
     key=tuple(row[u-k+1:u+1])
     seen.setdefault(key,[]).append(row[u+1])
   if n:
    choices=seen.get(tuple(row[i-n+1:i+1]),[])
    if choices:result[j,i]=1+(choices[-1]==row[i+1])+2*(len(set(choices))>1)
 return result
def sources():
 for a in ('news','med'):
  yield a+'fit',np.load('../xradial-scale-v1/'+a+'fit.npy')
  yield a+'held',np.load('../xradial-scale-v1/'+a+'held.npy')[-4096:]
 for a in ('xsum','arxiv'):
  yield a,np.load('../xradial-online-v1/'+a+'.npy')
if __name__=='__main__':
 flags=table()
 for name,x in sources():
  assert x.shape[1]==151 and x.min()>=0 and x.max()<len(flags)
  L=lengths(x[:,:-1],flags)
  rng=np.random.default_rng(71615)
  sub=x[:64,:-1]
  for i in range(1,151):
   trial=sub.copy()
   trial[:,i:]=rng.integers(2046,size=trial[:,i:].shape)
   assert np.array_equal(L[:64,:i],lengths(trial,flags)[:,:i])
  info=[name,len(x),L.size,int((L>0).sum()),np.bincount(L.ravel()).tolist()]
  if not name.endswith('fit'):
   R=repeat(x,L)
   info.extend([int((R>0).sum()),int((R>0).any(1).sum()),int(((R==2)|(R==4)).sum()),int((R>=3).sum())])
  print(info,flush=True)
  np.save(name+'-span.npy',L)
