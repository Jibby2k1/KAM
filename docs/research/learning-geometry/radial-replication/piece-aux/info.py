from pathlib import Path
import numpy as np, csv, math, sys
from analyze import load,export,models,panels
from run import perm
def main(phase):
 scores,_=load(phase)
 results=[]
 for (model,src,step,arm),v in scores.items():
  name=src.lower()
  u=np.load('../xpiecefresh-v1/'+name+'-span.npy')>1
  x=np.load('../xpiecefresh-v1/'+name+'.npy')
  if arm=='E':
   g=np.random.default_rng(47005)
   key=g.permutation(2046)[x[:,:-1]]+g.random(u.shape)
   new=key<np.partition(key.ravel(),u.sum())[u.sum()]
   assert new.sum()==u.sum()
  p=u.mean()
  entropy=-(p*math.log2(p)+(1-p)*math.log2(1-p))
  bits=entropy-v[:,:,2].mean(1)/math.log(2)
  results.append(dict(model=model,panel=src,arm=arm,step=step,bit={'R':'donor','E':'token'}.get(arm,'mix'),ones=p,entropy=entropy,probe_accuracy=v[:,:,3].mean(),bound=bits.mean(),minimum=bits.min(),maximum=bits.max()))
 export(phase+'-info.csv',results)
if __name__=='__main__':main(sys.argv[1])
