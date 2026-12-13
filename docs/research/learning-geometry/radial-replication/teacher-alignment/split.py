"""What changes at fixed parameters? All paired training slots, without student outputs."""
from teacher import build,V
import numpy as np,torch,csv
torch.set_num_threads(1)
f=np.load('fold.npy')
p=np.load('perm.npy')
w=np.concatenate([np.load('../xradial-scale-v1/'+s+'fit.npy') for s in ['news','med']]).astype(np.int64)
result={}
for fold in range(4):
 q=torch.tensor(build(w[f!=fold],2)['base'])
 q=(q/q.sum(-1,keepdims=True)).double().numpy()
 q/=q.sum(1,keepdims=True)
 norm=(q*q).sum(1)
 sq=norm[:,None]+norm[None,:]-2*(q@q.T)
 kl=(q*np.log(q)).sum(1)[:,None]-q@np.log(q).T
 for i,name in enumerate(['news','med']):
  d=(f==fold)&(np.arange(len(f))//16384==i)
  x=w[d,:-1].ravel()
  z=p[d].ravel()
  y=w[d,1:].ravel()
  a,b=.1*q[x,y],.1*q[z,y]
  c,r=.9+a,.9+b
  total=.1*kl[x,z]-a*np.log(a/b)+c*np.log(c/r)
  binary=c*np.log(c/r)+(1-c)*np.log((1-c)/(1-r))
  grad=.01*sq[x,z]
  proj=(a-b)**2*V/(V-1)
  assert min((total-binary).min(),binary.min(),(grad-proj).min())>-1e-12
  j=np.random.default_rng(1001+2*fold+i).choice(len(y),1024,replace=False)
  u,v=.1*q[x[j]],.1*q[z[j]]
  u[np.arange(len(j)),y[j]]+=.9
  v[np.arange(len(j)),y[j]]+=.9
  np.testing.assert_allclose(total[j],(u*np.log(u/v)).sum(1),atol=1e-12)
  np.testing.assert_allclose(grad[j],((u-v)**2).sum(1),atol=1e-12)
  for key in [name,'all']:
   result[key]=result.get(key,0)+np.array([len(x),total.sum(),binary.sum(),grad.sum(),proj.sum()])
with open('split.csv','w',newline='') as out:
 writer=csv.writer(out,lineterminator='\n')
 writer.writerow('source targets KL binary_KL alternative_KL_fraction squared_gradient projected_squared_gradient residual_fraction'.split())
 for k,(n,h,b,g,d) in result.items():
  writer.writerow([k,int(n),h/n,b/n,1-b/h,g/n,d/n,1-d/g])
