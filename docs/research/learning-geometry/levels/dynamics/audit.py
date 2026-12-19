"""Separate data generation, explicit memory likelihood, gradients, metrics and contrasts."""
import csv,math,itertools
import torch
import numpy as np
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
def records(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
pairs=[(.5,0.),(.5,.5),(1.,0.),(1.,.5)]
steps=[0,1,4,8,16,24,32,48,64,96,128]
rows=records('starts')
by={(int(z['block']),int(z['start']),z['arm'],int(z['step'])):z for z in rows}
assert len(rows)==len(by)==6336
def design(j):
 n=1536
 g=np.random.default_rng(71000+j)
 bit=lambda size:np.where(g.integers(0,2,size=size)==0,-1,1)
 t=bit(96).repeat(16)
 a,b=bit((2,n))
 ids=np.random.default_rng(71100+j).permutation(np.arange(16))
 def code(k):return (1,*[1 if k&i else -1 for i in [8,4,2,1]])
 p=np.array([code(i) for i in ids[4:]])
 nuisance=np.r_[p,-p][g.integers(0,24,n)]
 c=a*b*np.where(g.uniform(size=n)<.875,1,-1)
 target=np.stack([t*a*b,-t*a*b],1)*np.where(g.uniform(size=(n,2))<.8,1,-1)
 matrix=np.random.default_rng(71200+j).standard_normal((8,8))
 Q=np.zeros_like(matrix)
 for i,r in enumerate(matrix.T):
  v=r-Q@(Q.T@r)
  Q[:,i]=v/np.linalg.norm(v)
 def matrix_for(X):
  z=np.stack([X,X*[1,-1,-1,-1,-1,-1,-1,-1]],axis=1)@Q
  return np.concatenate([z,np.ones((*z.shape[:2],1))],axis=-1)
 X=matrix_for(np.column_stack([a,b,c,nuisance]))
 test=np.array(list(itertools.product([1,-1],repeat=8)))
 u=test[:,0]*test[:,1];rate=np.where(test[:,2]*u==1,.125,.875)/128
 reserved={code(i) for i in ids[:4]}
 omit=np.array([tuple(row[3:]*row[3]) in reserved for row in test])
 assert omit.sum()==64 and abs(rate[omit].sum()-.25)<1e-14
 return X,t,target,matrix_for(test),u,rate,omit
graderr=updateerr=scoreerr=identity=0.
measures=np.empty((24,11,6,4,5))
for j in range(24):
 archive=np.load('states/'+str(j)+'.npz')
 W=archive['theta'];grad=archive['gradient']
 x,T,y,X,u,rate,omit=design(j)
 for i in range(6):
  seed=71300+6*j+i
  rng=np.random.default_rng(seed)
  ref=np.r_[rng.standard_normal(72)/3,rng.standard_normal(8)*.15,np.zeros(8)]
  for a,(L,M) in enumerate(pairs):
   k=i*4+a
   assert np.array_equal(ref,W[0,k])
   w=torch.tensor(ref,requires_grad=True)
   z=torch.tensor(x)@w[:72].view(9,8)
   f=(L+M)*z.relu()+(L-M)*(-z).relu()
   gr=(z@w[72:80]+f@w[80:].tanh())/math.sqrt(8)
   p=gr.softmax(1)
   assignment=torch.stack([p,p.flip(1)],1)
   pure=.5+.3*torch.tensor(T[:,None,None]*y[:,:,None]*[1,-1])
   loss=-(pure*assignment).sum(-1).log().mean()
   loss.backward()
   graderr=max(graderr,abs(loss.item()-archive['first'][k]),np.max(abs(w.grad.numpy()-grad[k])))
   updateerr=max(updateerr,np.max(abs(ref-.03*w.grad.numpy()/(1e-8+abs(w.grad.numpy()))-W[1,k])))
   identity=max(identity,np.max(abs(grad[k,80:]-L*grad[4*i+2,80:]-M*grad[4*i+2,72:80])))
   disagreement=np.mean(np.sign(grad[k,80:])!=np.sign(grad[4*i+2,80:]))
   for it,e in enumerate(steps):
    w=W[it,k]
    z=X@w[:72].reshape(9,8)
    f=(L+M)*z.clip(min=0)+(L-M)*(-z).clip(min=0)
    q=(z@w[72:80]+f@np.tanh(w[80:]))/np.sqrt(8)
    signed=(q[:,0]-q[:,1])*u
    hit=.5+.5*np.sign(signed)
    good=.5+.3*np.tanh(signed*.5)
    ce=-.8*np.log(good)-.2*np.log(1-good)
    z=by[j,seed,'HRSM'[a],e]
    expected=[hit@rate,ce@rate,hit[omit]@rate[omit]/.25,signed.sum()**2/(256*(signed@signed)),np.linalg.norm(L*np.tanh(w[80:]))/np.sqrt(8)]
    measures[j,it,i,a]=expected
    actual=[float(z[f]) for f in ('key','nll','unseen','product_share','nonlinear_rms','first_sign_disagreement')]
    scoreerr=max(scoreerr,max(abs(np.array(actual)-[*expected,disagreement])))
print('576 reconstructed initial objectives, gradients and first updates. Max errors',graderr,updateerr)
print('First gradient decomposition residual',identity,'6336 saved evaluations peak error',scoreerr)
assert graderr<1e-10 and updateerr<1e-8 and identity<1e-13 and scoreerr<1e-10
for name in ['blocks','curve']:
 for z in records(name):
  a='HRSM'.index(z['arm']);it=steps.index(int(z['step']))
  vals=measures[:,it,:,a].mean(1)
  ref=vals[int(z['block'])] if name=='blocks' else vals.mean(0)
  for f,v in zip(('key','nll','unseen','product_share','nonlinear_rms'),ref):assert abs(v-float(z[f]))<1e-11
coeff={'S-H':[-1,0,1,0],'M-R':[0,-1,0,1],'H-R':[1,-1,0,0],'S-M':[0,0,1,-1],
       'L':[-.5,-.5,.5,.5],'Z':[.5,-.5,.5,-.5],'S-R':[0,-1,1,0],'L-Z':[-1,0,0,1],'interaction':[-1,1,1,-1]}
res=records('contrasts')
assert len(res)==18
rng=np.random.default_rng(71500)
weights=np.concatenate([rng.multinomial(24,np.full(24,1/24),1000) for _ in range(60)])
for z in res:
 d=measures[:,steps.index(int(z['step'])),:,:,0]@coeff[z['contrast']]
 vals=d.mean(1)
 x=np.sort(weights@vals/24)
 lo,hi=np.interp(np.array([.025/18,1-.025/18])*59999,np.arange(60000),x)
 n=int((vals>0).sum());m=int((vals<0).sum())
 deletion=[np.delete(vals,i).mean() for i in range(24)]
 for f,v in dict(estimate=vals.mean(),lower=lo,upper=hi,positive_blocks=n,negative_blocks=m,delete_min=min(deletion),delete_max=max(deletion)).items():
  assert abs(float(z[f])-v)<1e-11
 assert str(bool(vals.mean()>=.05 and lo>0 and n>=18))==z['positive_pass']
 assert str(bool(vals.mean()<=-.05 and hi<0 and m>=18))==z['negative_pass']
 assert str(bool(lo>-.05 and hi<.05))==z['within_margin']
print('All 18 endpoint estimates, adjusted intervals, block signs, deletion ranges and flags verified.')
