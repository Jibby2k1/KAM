"""Separate data generation, explicit memory likelihood, gradients, metrics and contrasts."""
import csv,math,itertools
import torch
import numpy as np
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
def records(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
arms='S H R M Hn Rn Hp Rp Rg He Re Me Sx Hx Rx Mx'.split()
pairs=[dict(S=(1.,0.),R=(.5,.5),M=(1.,.5),H=(.5,0.))[z[0]] for z in arms]
steps=[0,1,2,4,8,16,24,32,48,64,96,128]
rows=records('starts')
by={(int(z['block']),int(z['start']),z['arm'],int(z['step'])):z for z in rows}
assert len(rows)==len(by)==27648
def design(j):
 n=1536
 g=np.random.default_rng(740000+j)
 bit=lambda size:np.where(g.integers(0,2,size=size)==0,-1,1)
 t=bit(96).repeat(16)
 a,b=bit((2,n))
 ids=np.random.default_rng(740100+j).permutation(np.arange(16))
 def code(k):return (1,*[1 if k&i else -1 for i in [8,4,2,1]])
 p=np.array([code(i) for i in ids[4:]])
 nuisance=np.r_[p,-p][g.integers(0,24,n)]
 c=a*b*np.where(g.uniform(size=n)<.875,1,-1)
 target=np.stack([t*a*b,-t*a*b],1)*np.where(g.uniform(size=(n,2))<.8,1,-1)
 matrix=np.random.default_rng(740200+j).standard_normal((8,8))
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
# Post-decision validation, one start in each of six equally spaced blocks.
# Use all original pairs, explicit value predictions and stock CPU Adam.
stats=[]
for i in range(6):
 j=i*4
 X,T,Y,cube,u,rate,_=design(j)
 data=torch.tensor(X)
 Xtest=torch.tensor(cube)
 target=torch.tensor(Y==1)
 orient=torch.tensor(T)
 q=torch.tensor(u)
 truth=torch.tensor(rate)
 ref=np.load('states/'+str(j)+'.npz')
 select=slice(16*i,16*i+16)
 base=ref['theta'][:,select]
 factor=ref['scale'][select]
 l,m=torch.tensor(pairs).T
 A=[torch.nn.Parameter(torch.tensor(w[:80])) for w in base[0]]
 B=[torch.nn.Parameter(torch.tensor(w[80:])) for w in base[0]]
 opt=torch.optim.Adam([{'params':[w]} for w in A+B],lr=.03,foreach=False)
 def logits(w,x):
  z=torch.einsum('npi,sij->snpj',x,w[:,:72].reshape(16,9,8))
  b=w[:,80:].tanh()
  slope=w[:,72:80]+m[:,None]*b
  coeff=l[:,None]*b
  raw=(slope[:,None,None]*z+coeff[:,None,None]*z.abs()).sum(-1)/math.sqrt(8)
  return raw[:,:,0]-raw[:,:,1]
 for step in range(129):
  w=torch.cat((torch.stack(A),torch.stack(B)),1)
  if step in steps:
   s=steps.index(step)
   with torch.no_grad():
    margin=logits(w,Xtest)*q
    y=.2+.6*margin.sigmoid()
    key=(.5+.5*margin.sign())@truth
    nll=(-.8*y.log()-.2*torch.log1p(-y))@truth
    for k,a in enumerate(arms):
     z=by[j,740300+6*j+i,a,step]
     stats.append((step,np.max(abs(w[k].numpy()-base[s,k])),abs(key[k].item()-float(z['key'])),abs(nll[k].item()-float(z['nll']))))
  if step==128:break
  opt.zero_grad()
  prob=.5+.3*orient*(2*logits(w,data).sigmoid()-1.)
  output=torch.stack([prob,1.-prob],2)
  loss=-torch.where(target,output,1.-output).log().mean((1,2))
  loss.sum().backward()
  for k,a in enumerate(arms):
   lr=.03*(factor[k] if a=='Rg' and step==0 else 1)
   opt.param_groups[k]['lr']=lr
   opt.param_groups[16+k]['lr']=lr*(factor[k] if a.endswith('p') or (a.endswith('n') and step==0) else 1.)
  opt.step()
  if step==0:
   with torch.no_grad():
    for k,a in enumerate(arms):
     if a.endswith(('x','e')):
      B[k].copy_((B[0].tanh()/l[k]).atanh())
      A[k].copy_(A[0]);A[k][72:]-=m[k]*B[k].tanh()
     if a.endswith('x'):
      del opt.state[A[k]]
      del opt.state[B[k]]
assert len(stats)==1152
print('Post-decision replay, six starts in distinct equally spaced blocks, all 16 arms, 1152 saved states')
print('Using archived rate multipliers, uncompressed pairs, stock Adam and direct effective coefficients')
for step in steps:
 print(step,'maximum drift in parameters / key / NLL',*np.max([a[1:] for a in stats if a[0]==step],axis=0))
