import numpy as np
r=np.load('timing.npz')
rng=np.random.default_rng(99248)
for i,x in enumerate(r['x']):
 print(['News','PubMed'][i])
 print('full sign early middle late rest')
 print('PPL',np.exp(x[:,:,-1].mean((0,-1))).round(4))
 f,s,e,m,l,a=x[:,:,-1].transpose(1,0,2)
 blocks=rng.integers(32,size=(20000,32));seeds=rng.integers(9,size=(20000,9))
 for label,z in zip(['early','middle','late','rest','sign-rest','sign-early','early-late'],[e-f,m-f,l-f,a-f,s-a,s-e,e-l]):
  vs=z.mean(1);wins=(vs>0).sum()
  lb=np.quantile(z.mean(0)[blocks].mean(1),.05/28)
  ls=np.quantile(vs[seeds].mean(1),.05/28)
  print(label,np.round(1000*np.array([z.mean(),lb,ls]),4),wins,'pass',wins>=8 and min(ls,lb)>0 and z.mean()>=.001)
 print('interaction',1000*(s-e-a+f).mean())
 print('excess mnat',((x-x[:,0:1]).mean((0,-1))*1000).round(3))
