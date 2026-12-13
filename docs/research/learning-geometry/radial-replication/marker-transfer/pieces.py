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
