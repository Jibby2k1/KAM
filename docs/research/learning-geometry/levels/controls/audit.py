"""Independent construction, explicit assignment, likelihood, gradients and resampling."""
import numpy as np, torch, csv, itertools, hashlib, math
from pathlib import Path
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def rows(s):
 with open(s+'.csv') as f:return list(csv.DictReader(f))
for f in ('LOCK','CODE','TRAINED','CALIBRATED','SCORED','REDUCED'):
 for l in Path(f+'.sha').read_text().splitlines():
  h,p=l.split()
  assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
order=np.random.default_rng(69010).permutation(np.arange(16))
def pattern(k):
 return tuple([1]+[1 if k&x else -1 for x in (8,4,2,1)])
def bank(test):
 a=np.array([pattern(i) for i in (order[:4] if test else order[4:])])
 return np.vstack([a,-a])
assert len(set(map(tuple,np.vstack([bank(False),bank(True)]))))==32
A=np.random.default_rng(69015).standard_normal((8,8))
# Reconstruct the Haar draw by Gram-Schmidt with positive diagonal.
Q=np.zeros_like(A)
for i,z in enumerate(A.T):
 v=z-Q@(Q.T@z)
 Q[:,i]=v/np.linalg.norm(v)
assert np.max(abs(Q.T@Q-np.eye(8)))<1e-13
def inputs(id,version,r,edit=''):
 n={11:96,12:48,13:192}[id]
 N=n*16
 rng=np.random.default_rng(69000+id)
 bit=lambda m:np.where(rng.integers(2,size=m)>0,1.,-1.)
 T=bit(n).repeat(16);a,b=bit(N),bit(N)
 K=bank(id==13)
 noise=K[rng.integers(len(K),size=N)]
 assert set(map(tuple,noise))==set(map(tuple,K))
 U=a*b
 S=U*np.where(rng.random(N)<r,1.,-1.)
 Y=np.column_stack((T*U,-T*U))*np.where(rng.random((N,2))<.8,1.,-1.)
 J=bit(N)
 if edit=='erase':a*=0
 if edit=='flip':a*=-1
 raw=np.stack([np.column_stack((a,c*b,c*S,c*noise)) for c in (1,-1)],1)
 if version=='rotated':raw=raw@Q
 return np.concatenate((raw,np.ones((N,2,1))),2),U,T,Y,J
modes=[m+c for m in 'DSRB' for c in 'OKGJ']
allm=modes+['coord2','coord3','oracle','uniform']
def first(seed,data,archive):
 x,U,T,Y,J=map(torch.tensor,data)
 rng=np.random.default_rng(seed)
 init=torch.tensor(np.r_[rng.standard_normal(72)/3,rng.standard_normal(8)*.15,np.zeros(8)])
 assert np.all(init.numpy()==archive['theta'][0])
 vals=[]
 for i,(m,c) in enumerate(modes):
  w=init.clone().requires_grad_()
  z=x@w[:72].view(9,8)
  f={'D':z,'S':torch.abs(z),'R':torch.maximum(z,torch.zeros_like(z)),'B':z*z[:,:,[1,2,3,4,5,6,7,0]]}[m]
  g=(z@w[72:80]+f@w[80:].tanh())/math.sqrt(8)
  p=g.softmax(1)
  weights=torch.stack((p,p.flip(1)),1)
  target=Y[:,:,None]*T[:,None,None]*torch.tensor([1.,-1.])
  loss=-(weights*(.5+.3*target)).sum(-1).log().mean()
  if c=='G':loss-=.25*p[torch.arange(len(p)),(U<0).long()].log().mean()
  if c in 'KJ':
   h=target if c=='K' else target*J[:,None,None]
   loss-=.25*(weights*torch.exp(-.5*(1-h)**2)).sum(-1).mean(1).log().mean()
  loss.backward()
  new=(w-.03*w.grad/(w.grad.abs()+1e-8)).detach().numpy()
  vals.append([abs(loss.item()-archive['cost'][0,i]),np.max(abs(w.grad.numpy()-archive['gradient'][i])),np.max(abs(new-archive['theta'][1,i]))])
 return np.max(vals,axis=0)
def margins(w,x):
 z=x@w[:72].reshape(9,8)
 return [(z@w[72:80]+f@np.tanh(w[80:]))/np.sqrt(8.) for f in [z,abs(z),np.maximum(z,0),z*np.concatenate([z[:,:,1:],z[:,:,:1]],2)]]
def logits(w,x,i):
 g=margins(w,x)[i//4]
 return g[:,0]-g[:,1]
def sigmoid(x):return .5+.5*np.tanh(x/2)
def pair(p,T,U,Y):
 q=.2+.6*np.where(T==1,p,1-p)
 pred=np.stack([q,1-q],axis=1)
 true=.5+.3*np.stack([U*T,-U*T],axis=1)
 l1,l0=-np.log(pred),-np.log(1-pred)
 return {'nll':(true*l1+(1-true)*l0).mean(1),'sampled_nll':np.where(Y>0,l1,l0).mean(1),'wrong':((1-true)*l1+true*l0).mean(1),'key':.5+.5*U*np.sign(p-.5),'prob_mse':((true-pred)**2).mean(1)}
C={(s['version'],s['regime'],int(s['seed']),s['arm']):s for s in rows('scales')}
assert len(C)==384
values=np.load('units/values.npz')
maximum=0.;starts=[];scales_checked=0;units=0
for ver,(reg,r) in itertools.product(['visible','rotated'],[('skew',.875),('even',.5)]):
 data=inputs(11,ver,r)
 cx,cu,ct,cy,_=inputs(12,ver,r)
 for k,s in enumerate(range(7311,7317)):
  F=np.load(f'fits/{ver}-{s}-{reg}.npz')
  starts.append(first(s,data,F))
  W=F['theta'][-1]
  scales=[]
  for i,m in enumerate(modes):
   l=logits(W[i],cx,i)
   choices=(.25,.5,1.,2.,4.)
   costs=[pair(sigmoid(a*l),ct,cu,cy)['sampled_nll'].mean() for a in choices]
   ref=C[ver,reg,s,m]
   assert float(ref['scale'])==choices[np.argmin(costs)]
   assert max(abs(x-float(ref['nll'+str(j)])) for j,x in enumerate(costs))<1e-12
   scales.append(float(ref['scale']));scales_checked+=1
  for shift,p in [('high',.875),('neutral',.5),('reversed',.125)]:
   key=ver+'_'+reg+'_'+shift+'_'
   x,u,t,y,_=inputs(13,ver,p)
   xe=inputs(13,ver,p,'erase')[0]
   xf=inputs(13,ver,p,'flip')[0]
   for i,m in enumerate(allm):
    def route(xx):
     if m=='uniform':return np.full(len(xx),.5)
     if m=='oracle':return .5+.5*u*(1 if xx is x else -1 if xx is xf else 0)
     if m.startswith('coord'):return .5+.5*np.sign(xx[:,0,int(m[-1])-1])
     return sigmoid(logits(W[i],xx,i)*scales[i])
    z=pair(route(x),t,u,y)
    z.update(noA_key=.5+.5*u*np.sign(route(xe)-.5),flipA_key=.5-.5*u*np.sign(route(xf)-.5),
             joint_swap=pair(route(x),-t,u,-y)['nll'],removed=np.full(len(x),np.log(2)))
    for field,b in z.items():
     err=np.max(abs(b.reshape(192,16).mean(1)-values[key+field][k,i]))
     assert err<1e-11,(key,s,m,field,err)
     maximum=max(maximum,err)
     units+=192
print('Nuisance patterns partitioned 24/8. Rotation orthogonality error',np.max(abs(Q.T@Q-np.eye(8))))
diff=np.max(starts,axis=0)
print('384 first losses, gradients and updates. Max drift by field',diff)
assert np.all(diff<[1e-11,1e-10,1e-8])
print(scales_checked,'calibrated scales,',units,'source-level metrics. Max error',maximum)
target=rows('contrast')
assert len(target)==120
M=[]
for a in target:
 key='_'.join([a['version'],a['regime'],a['shift']])+'_'
 ctrl=a['control']; metric=a['measure']
 base=values[key+metric][:,4]
 if ctrl in ('wrong','eraseA'):other=values[key+('wrong' if ctrl=='wrong' else 'noA_key')][:,4]
 else:other=values[key+metric][:,allm.index(ctrl)]
 change=(1 if metric=='key' else -1)*(base-other)
 for j,q in enumerate(change):assert abs(q.mean()-float(a['s'+str(7311+j)]))<1e-12
 M.append(change)
mat=np.stack(M)
weights=np.random.default_rng(69014).multinomial(192,np.full(192,1/192),size=60000)
for i,a in enumerate(target):
 v=mat[i]
 samp=np.sort(weights@v.mean(0)/192)
 bounds=np.interp(np.array([.025/120,1-.025/120])*59999,np.arange(60000),samp)
 assert np.max(abs(bounds-[float(a['lower']),float(a['upper'])]))<1e-11
 assert abs(v.mean()-float(a['saving']))<1e-11
 n=(v.mean(1)>0).sum()
 ok=(v.mean()>=(.01 if a['measure']=='nll' else .05)) and bounds[0]>0 and n>=5
 assert n==int(a['positive']) and str(ok)==a['passed']
for d in rows('decisions'):
 group=[z for z in target if all(z[k]==d[k] for k in ('version','regime','shift'))]
 n=sum(a['passed']=='True' for a in group)
 assert len(group)==15 and int(d['passed'])==n and str(n==15)==d['success']
print('120 contrasts, all adjusted intervals, starts and eight decisions verified.')
