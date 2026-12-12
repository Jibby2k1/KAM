import numpy as np
def tests(x):
 rng=np.random.default_rng(603001)
 diff=x[:,:,:,[0,3,2]]-x[:,:,:,1:2]
 bounds=[]
 for src in range(2):
  a=diff[1,src,:,:,-1,:]
  b=rng.integers(64,size=(20000,64))
  s=rng.integers(9,size=(20000,9))
  bounds.append([[np.quantile(v[b].mean(1),.05/12) for v in a.mean(0)],
                 [np.quantile(v[s].mean(1),.05/12) for v in a.mean(-1).T]])
 lo=np.array(bounds)
 mean=diff.mean((2,5))
 wins=(diff.mean(-1)>0).sum(2)
 ok=(mean[1,:,:,-1]>=.001)&(wins[1,:,:,-1]>=8)&(lo.min(1)>0)
 return mean,wins,lo,ok
if __name__=='__main__':
 r=np.load('summary.npz')
 x=r['loss']
 avg=x.mean((2,5));mean,wins,lo,ok=tests(x)
 np.set_printoptions(precision=6,suppress=True)
 print('dot radial detach temperature, NLL',avg)
 print('PPL 512,1024',np.exp(avg[...,[2,4]]))
 print('savings vs dot, temp, detach',mean)
 print('wins',wins)
 print('bounds: source by article/seed by comparator',lo,'pass',ok)
 print('median seconds',np.median(r['times'][...,-1],axis=2))
 print('fraction clipped', (r['norm']>1).mean((2,4)))
 print('key norm, sd, entropy by layer',r['stats'][:,:,:,:,-1].mean((2,5)))
