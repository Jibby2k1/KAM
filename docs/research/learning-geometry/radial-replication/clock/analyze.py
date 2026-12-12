import numpy as np
r=np.load('clock.npz')
rng=np.random.default_rng(27411)
for i,x in enumerate(r['x']):
 print(['News','PubMed'][i])
 y=x[:,:,[1,2]]-x[:,:,0:1]
 e=y[:,:,0,1:3];l=y[:,:,1,4:6]
 print('switch and recovery by order in millinats')
 for a in [e,l]:print((1000*a.mean((0,3))).round(4))
 blocks=rng.integers(32,size=(20000,32));seeds=rng.integers(9,size=(20000,9))
 for label,d in zip(['difference','immediate','early','late'],[(e-l)[:,:,1],(e-l)[:,:,0],e[:,:,1],l[:,:,1]]):
  z=d.mean(1)
  vs=z.mean(1);wins=(vs>0).sum()
  lb=np.quantile(z.mean(0)[blocks].mean(1),.05/16)
  ls=np.quantile(vs[seeds].mean(1),.05/16)
  print(label,np.round(1000*np.array([z.mean(),lb,ls]),4),wins,'pass',wins>=8 and min(ls,lb)>0 and z.mean()>=.001)
 print('clean PPL',np.exp(x[:,:,0].mean((0,1,3))).round(3))
 print('train loss first/last',r['train'][i][:,:,0,:32].mean(),r['train'][i][:,:,0,-32:].mean())
 for a,k,j in [(1,128,2),(2,640,5)]:
  u=r['motion'][i][:,:,[0,a],k:k+128]
  print('paths clean vs perturbed',(u[...,0].sum(-1).mean((0,1))).round(4),'fractional',(u[...,0]/u[...,1]).sum(-1).mean((0,1)).round(4))
  print('weight, key relative gap at switch and recovery',r['gap'][i][:,:,:,a-1,j:j+2].mean((0,1)).round(4))
