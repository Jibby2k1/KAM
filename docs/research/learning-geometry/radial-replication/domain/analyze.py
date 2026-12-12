import numpy as np
r=np.load('domain.npz')
rng=np.random.default_rng(870119)
def contrast(x):
 return x[:,:,[0,2,4]]-x[:,:,[1,3,3]]
def samples(d,n):
 out=[]
 for _ in range(100):
  idx=rng.integers(n,size=(200,n))
  out.append(d[:,idx].mean(-1))
 return np.quantile(np.concatenate(out,1),.05/24,axis=1)
for i,x in enumerate(r['x']):
 print(['News','PubMed'][i],'dot radial dotT radialT cosT')
 print('train last 64',r['loss'][i,:,:,:,-64:].mean((0,1,3)).round(5))
 print('temperature',r['temp'][i,:,:,:,-1].mean((0,1,4)).round(4))
 for j,name in enumerate(['arXiv','C4']):
  v=x[:,:,:,j]
  avg=v.mean((0,1,3))
  print(name,'NLL',avg.round(6),'PPL',np.exp(avg).round(3),'BPB',(avg*307200/r['nbytes'][j]/np.log(2)).round(5))
  z=contrast(v)*1000
  seeds=z.mean((1,3));orders=z.mean((0,3));mean=seeds.mean(0)
  wins=(seeds>0).sum(0)
  articles=samples(z.mean((0,1)),2048)
  starts=samples(seeds.T,9)
  passed=(mean>=1)&(wins>=8)&(orders.min(0)>0)&(articles>0)&(starts>0)
  print('mean, article and start lower bounds, order 1, order 2')
  print(np.stack([mean,articles,starts,*orders],1).round(4))
  print('wins',wins,'pass',passed)
