from core import *
def fit(v,r,seed):
 raw,U,T,y,J=base_data(69011,96,regimes[r])
 x=transform(raw,v)
 theta=init(seed).requires_grad_()
 opt=t.optim.Adam([theta],lr=.03,foreach=False)
 states=[theta.detach().numpy().copy()];cost=[]
 for i in range(128):
  opt.zero_grad()
  obj=objective(theta,x,U,T,y,J)
  obj.sum().backward()
  if i==0:g=theta.grad.detach().numpy().copy()
  opt.step()
  if i+1 in steps:states.append(theta.detach().numpy().copy())
  cost.append(obj.detach().numpy())
 assert np.isfinite(states).all() and np.isfinite(cost).all()
 name=f'fits/{v}-{seed}-{r}.npz'
 with open(name,'xb') as f:np.savez_compressed(f,theta=states,steps=steps,cost=cost,gradient=g)
 print(v,r,seed,'done',flush=True)
 return name
if __name__=='__main__':
 check('LOCK.sha');check('CODE.sha')
 t.set_num_threads(3);t.set_num_interop_threads(1)
 files=[fit(v,r,s) for v in versions for r in regimes for s in seeds]
 seal('TRAINED.sha',['CODE.sha']+files)
