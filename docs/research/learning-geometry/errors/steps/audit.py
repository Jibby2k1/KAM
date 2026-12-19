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
matches={(int(z['block']),int(z['start']),z['arm']):z for z in records('matches')}
assert len(matches)==2304
def forward(w,X,L,M):
 z=X@w[:72].reshape(9,8)
 f=(L+M)*np.maximum(z,0)+(L-M)*np.maximum(-z,0)
 q=(z@w[72:80]+f@np.tanh(w[80:]))/np.sqrt(8)
 return q[:,0]-q[:,1]
def train_gradient(w,x,T,y):
 W=torch.tensor(w,requires_grad=True)
 Z=torch.einsum('bhi,sij->sbhj',torch.tensor(x),W[:,:72].reshape(16,9,8))
 L,M=torch.tensor(pairs).T[:,:,None,None,None]
 f=(L+M)*Z.relu()+(L-M)*(-Z).relu()
 g=(Z*W[:,None,None,72:80]+f*W[:,None,None,80:].tanh()).sum(-1)/math.sqrt(8)
 p=g.softmax(2)
 assignment=torch.stack([p,p.flip(-1)],-1)
 pure=.5+.3*torch.tensor(T[:,None,None]*y[:,:,None]*[1,-1])
 loss=-(pure*assignment).sum(-1).log().mean((1,2))
 loss.sum().backward()
 return loss.detach().numpy(),W.grad.numpy()
def peak(x):return np.max(abs(x))
def geometry(a,b):
 return np.linalg.norm(a)/np.linalg.norm(b),float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),peak(a-b)
graderr=err1=err2=scoreerr=matcherr=exacterr=0.
measures=np.empty((24,len(steps),6,16,5))
for j in range(24):
 archive=np.load('states/'+str(j)+'.npz')
 W=archive['theta'];grad=archive['gradient']
 x,T,y,X,u,rate,omit=design(j)
 for i in range(6):
  seed=740300+6*j+i
  rng=np.random.default_rng(seed)
  ref=np.r_[rng.standard_normal(72)/3,rng.standard_normal(8)*.15,np.zeros(8)]
  sl=slice(16*i,16*(i+1))
  assert np.array_equal(np.tile(ref,(16,1)),W[0,sl])
  loss,g=train_gradient(W[0,sl],x,T,y)
  _,g2=train_gradient(W[1,sl],x,T,y)
  graderr=max(graderr,peak(loss-archive['loss'][sl]),peak(g-grad[sl]))
  step1=-.03*g/(1e-8+abs(g))
  m=(.9*g+g2)/1.9
  v=(.999*g*g+g2*g2)/1.999
  step2=-.03*m/(1e-8+np.sqrt(v))
  for a,(L,M) in enumerate(pairs):
   k=16*i+a
   name=arms[a]
   factor=archive['scale'][k]
   obs=matches[j,seed,name]
   assert abs(factor-float(obs['rate_factor']))<1e-14
   if name in ['Hn','Rn','Hp','Rp']:
    step1[a,80:]*=factor
    if name.endswith('p'):step2[a,80:]*=factor
   elif name=='Rg':step1[a]*=factor
   else:assert factor==1.
   if name.endswith('x'):step2[a]=-.03*g2[a]/(1e-8+abs(g2[a]))
   q=W[1,k]
   if name.endswith('x') or name.endswith('e'):
    base=W[1,sl.start]
    exacterr=max(exacterr,peak(q[:72]-base[:72]),peak(q[72:80]+M*np.tanh(q[80:])-base[72:80]),peak(L*np.tanh(q[80:])-np.tanh(base[80:])))
   else:err1=max(err1,peak(ref+step1[a]-q))
   err2=max(err2,peak(q+step2[a]-W[2,k]))
   def change(xx):
    z0=forward(ref,xx,1.,0.)
    delta=forward(q,xx,L,M)-z0
    reference=forward(W[1,sl.start],xx,1.,0.)-z0
    return geometry(delta,reference)
   for prefix,vv in [('train',change(x)),('cube',change(X)),('bend',geometry(L*np.tanh(q[80:]),np.tanh(W[1,sl.start,80:])))]:
    for h,b in zip(['ratio','cosine','max_error'],vv):
     matcherr=max(matcherr,abs(float(obs[prefix+'_'+h])-b))
    if name.endswith(('x','e')):exacterr=max(exacterr,vv[2])
    if prefix=='train' and name=='Rg' or prefix=='bend' and name.endswith(('n','p')):assert abs(vv[0]-1)<1e-10
   for it,e in enumerate(steps):
    w=W[it,k]
    signed=forward(w,X,L,M)*u
    hit=.5+.5*np.sign(signed)
    good=.5+.3*np.tanh(signed*.5)
    ce=-.8*np.log(good)-.2*np.log(1-good)
    z=by[j,seed,name,e]
    expected=[hit@rate,ce@rate,hit[omit]@rate[omit]/.25,signed.sum()**2/(256*(signed@signed)),np.linalg.norm(L*np.tanh(w[80:]))/np.sqrt(8)]
    measures[j,it,i,a]=expected
    actual=[float(z[f]) for f in ('key','nll','unseen','product_share','bend_rms')]
    scoreerr=max(scoreerr,peak(np.array(actual)-expected))
print('2304 reconstructed losses/gradients, updates one and two. Maximum errors',graderr,err1,err2)
print('Function and coefficient match error',exacterr,'diagnostic drift',matcherr,'27648 saved measures peak drift',scoreerr)
assert graderr<1e-10 and err1<1e-8 and err2<1e-8 and scoreerr<1e-10 and exacterr<1e-10 and matcherr<1e-10
for name in ['blocks','curve','summary']:
 for z in records(name):
  a=arms.index(z['arm'])
  for e in ([32,128] if name=='summary' else [int(z['step'])]):
   vals=measures[:,steps.index(e),:,a].mean(1)
   ref=vals[int(z['block'])] if name=='blocks' else vals.mean(0)
   for f,v in zip(('key','nll','unseen','product_share','bend_rms'),ref):
    assert abs(float(z[f+'_'+str(e) if name=='summary' else f])-v)<1e-11
  if name=='summary':
   for k in list(z)[1:11]:
    assert abs(float(z[k])-np.mean([float(v[k]) for v in matches.values() if v['arm']==z['arm']]))<1e-12
res=records('contrasts')
assert len(res)==36
rng=np.random.default_rng(740500)
weights=np.concatenate([rng.multinomial(24,np.full(24,1/24),1000) for _ in range(60)])
for z in res:
 v=measures[:,steps.index(int(z['step'])),:,:,0]
 ct=z['contrast']
 if ct in ['L','Z','L-Z','interaction']:
  coeff={'L':[.5,-.5,-.5,.5],'Z':[.5,.5,-.5,-.5],'L-Z':[0,-1,0,1],'interaction':[1,-1,1,-1]}
  d=v[:,:,12:]@coeff[ct]
 else:
  a,b=ct.split('-')
  d=v[:,:,arms.index(a)]-v[:,:,arms.index(b)]
 vals=d.mean(1)
 x=np.sort(weights@vals/24)
 lo,hi=np.interp(np.array([.025/36,1-.025/36])*59999,np.arange(60000),x)
 n=int((vals>0).sum());m=int((vals<0).sum())
 deletion=[np.delete(vals,i).mean() for i in range(24)]
 for f,u in dict(estimate=vals.mean(),lower=lo,upper=hi,positive_blocks=n,negative_blocks=m,delete_min=min(deletion),delete_max=max(deletion)).items():
  assert abs(float(z[f])-u)<1e-11
 assert str(bool(vals.mean()>=.05 and lo>0 and n>=18))==z['positive_pass']
 assert str(bool(vals.mean()<=-.05 and hi<0 and m>=18))==z['negative_pass']
 assert str(bool(lo>-.05 and hi<.05))==z['within_margin']
print('All matched summaries, 36 contrasts, intervals, block signs, deletion ranges and flags verified.')
