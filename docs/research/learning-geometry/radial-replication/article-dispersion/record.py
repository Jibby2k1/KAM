import numpy as np
from mixture import evaluate,grid
def record(v,coef):
 c,n=v[:,[2,1]].numpy().reshape(-1,150,2).transpose(2,0,1)
 a,b,w,o=evaluate(c,n)
 def fixed(s):return -np.log((1-s)*c+s*n)
 losses=np.stack([a,b,fixed(.5),fixed(coef[1].item()),fixed(coef[0].item())],axis=-1)
 block=losses.reshape(-1,4800,5).mean(1)
 path=np.stack([w,w*w,a,b,losses[:,:,2]],-1).reshape(-1,32,150,5).mean(1)
 # Independent sequential check with normalized linear probabilities.
 post=np.full((len(c),len(grid)),1/len(grid))
 for j in range(150):
  np.testing.assert_allclose(post@grid,w[:,j],atol=1e-11,rtol=0)
  post*=c[:,j,None]*(1-grid)+n[:,j,None]*grid
  post/=post.sum(1,keepdims=True)
 return np.column_stack([block,o.reshape(-1,32).mean(1)/150]),path
