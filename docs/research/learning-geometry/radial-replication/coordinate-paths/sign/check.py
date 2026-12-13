from jac import *
from both import match
from pathlib import Path
import glob
@t.no_grad()
def apply(name):
 model,seed,arm=name.split('.')[0].split('-')
 state,mu,L,u,states=t.load(name,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if arm=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state)
 m=m.double().requires_grad_(False)
 u=u.numpy();cache=[];timings=[]
 prior=np.load('../xpiecespectrum-v1/'+name[:-3]+'.npy')
 err=0.
 for j,hs in enumerate(states):
  rows=[]
  labels=np.load('../xpiececpuradius-v1/'+['xsum','arxiv'][j]+'.npy')[:256:4,96]
  for i,h in enumerate(hs.double()):
   x=h[-1];call=local(m,h)
   log=call(x);lp=log.log_softmax(0);prob=lp.exp()
   start=time.perf_counter()
   J=t.func.jacfwd(call)(x)
   mid=time.perf_counter()
   E=jac(m,h)
   end=time.perf_counter()
   timings.append([mid-start,end-mid])
   err=max(err,float((J-E).abs().max()))
   assert err<1e-9
   J=J@L;J=J-prob@J;G=(J.T@(prob[:,None]*J)).numpy()
   z=t.linalg.solve_triangular(L,(x-mu)[:,None],upper=False).flatten().numpy()
   c=z@u
   a,b=[match(G,u,z,False,sgn) for sgn in (1,-1)]
   np.testing.assert_allclose(a[4].mean(0),b[4].mean(0),atol=1e-10)
   np.testing.assert_allclose(a[3].mean(),b[3].mean(),atol=1e-10)
   y=int(labels[i])
   def edit(d):
    ln=call(x-c*(L@t.from_numpy(d))).log_softmax(0)
    return [(prob@(lp-ln)).item(),(lp[y]-ln[y]).item()]
   obs=np.array([[edit(d) for d in pair[4]] for pair in (a,b)])
   erase=edit(u)
   expected=prior[j,i]
   np.testing.assert_allclose([erase[0],*a[:3],*a[3],*obs[0,:,0]],expected[1:9],atol=1e-9,rtol=1e-8)
   rows.append([*a[:3],*erase,*obs.mean(1).flatten(),np.linalg.norm(a[4][0]-b[4][0])])
  cache.append(rows)
 out=np.array(cache)
 assert np.isfinite(out).all()
 np.save(name+'.npy',out)
 print(name,err,np.median(timings,0),flush=True)
if __name__=='__main__':
 t.set_num_threads(2);t.use_deterministic_algorithms(True)
 for name in sys.argv[1:]:apply(name)
