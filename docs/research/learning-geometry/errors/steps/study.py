"""Matched paired retrieval dynamics on independent randomized training blocks."""
import csv,hashlib,itertools,math,os
from pathlib import Path
import numpy as np
import torch as t
t.set_num_threads(3)
t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
os.umask(0o077)
assert __debug__
names='S H R M Hn Rn Hp Rp Rg He Re Me Sx Hx Rx Mx'.split()
size=len(names)
index={n:i for i,n in enumerate(names)}
config={'S':(1.,0.),'H':(.5,0.),'R':(.5,.5),'M':(1.,.5)}
times=[0,1,2,4,8,16,24,32,48,64,96,128]
L,M=[t.tensor(v).repeat(6)[:,None,None] for v in zip(*[config[a[0]] for a in names])]
def flag(labels):
 return t.tensor([n in labels.split() for n in names]).repeat(6)
def verify():
 for f in ['LOCK.sha','CODE.sha']:
  for line in Path(f).read_text().splitlines():
   digest,name=line.split()
   assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
def save(name,d):
 with open(name+'.csv','x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
def panel(j):
 rng=np.random.default_rng(740000+j)
 sign=lambda *s:2*rng.integers(2,size=s)-1
 T=sign(96,1);A=sign(96,16);B=sign(96,16)
 U=A*B
 pos=np.array([(1,*z) for z in itertools.product([-1,1],repeat=4)])
 sub=pos[np.random.default_rng(740100+j).permutation(16)[4:]]
 bank=np.vstack([sub,-sub])
 noise=bank[rng.integers(24,size=A.shape)]
 assert len(np.unique(noise.reshape(-1,5),axis=0))==24
 C=U*np.where(rng.random(A.shape)<.875,1,-1)
 obs=np.where(rng.random((*A.shape,2))<.8,1,-1)*(T*U)[...,None]*[1,-1]
 target=.5+.25*T*(obs[:,:,0]-obs[:,:,1])
 raw=np.concatenate([A[...,None],B[...,None],C[...,None],noise],2).reshape(-1,8)
 Q,R=np.linalg.qr(np.random.default_rng(740200+j).standard_normal((8,8)))
 Q=Q*np.sign(R.diagonal())
 def rotate(a):
  x=np.stack([a,a*[1,-1,-1,-1,-1,-1,-1,-1]],axis=1)@Q
  return t.tensor(np.column_stack([x.reshape(-1,8),np.ones(2*len(a))]))
 all_x=np.array(list(itertools.product([-1,1],repeat=8)))
 u=t.tensor(all_x[:,0]*all_x[:,1],dtype=t.float64)
 mass=t.tensor(np.where(all_x[:,2]==u.numpy(),1.,7.)/1024)
 hold=t.tensor([not np.any((row[3:]==bank).all(1)) for row in all_x])
 assert hold.sum()==64 and mass[hold].sum()==.25 and mass.sum()==1.
 patterns,ids,counts=np.unique(raw,axis=0,return_inverse=True,return_counts=True)
 target_mean=np.bincount(np.ravel(ids),weights=target.ravel())/counts
 return rotate(patterns),t.tensor(target_mean),t.tensor(counts/1536.),(rotate(all_x),u,mass,hold)
def create(j):
 params=[]
 for i in range(6):
  rng=np.random.default_rng(740300+6*j+i)
  params.extend([np.r_[rng.standard_normal((9,8)).ravel()/3,.15*rng.standard_normal(8),np.zeros(8)]]*size)
 return t.tensor(np.stack(params),requires_grad=True)
def margin(w,x,L=L,M=M):
 z=x@w[:,:72].reshape(-1,9,8)
 h=L*z.abs()+M*z
 g=(z*w[:,None,72:80]+h*w[:,None,80:].tanh()).sum(2).reshape(len(w),-1,2)/math.sqrt(8.)
 return g[:,:,0]-g[:,:,1]
def risk(w,x,y,weights):
 p=.2+.6*margin(w,x).sigmoid()
 return -(y*p.log()+(1-y)*t.log1p(-p))@weights
@t.no_grad()
def measure(w,cube):
 x,u,mass,hold=cube
 d=margin(w,x)
 signed=d*u
 key=.5+.5*signed.sign()
 correct=.2+.6*signed.sigmoid()
 nll=-.8*correct.log()-.2*t.log1p(-correct)
 energy=signed.mean(1).square()/d.square().mean(1)
 strength=(L[:,0]*w[:,80:].tanh()).square().mean(1).sqrt()
 return t.stack([key@mass,nll@mass,4*key[:,hold]@mass[hold],energy,strength],dim=1).numpy()
def root(fn,hi):
 lo=t.zeros_like(hi)
 assert (fn(lo)<0).all()
 for j in range(7):
  bad=fn(hi)<0
  if not bad.any():break
  assert hi[bad].max()<64
  hi[bad]*=2
 assert (fn(hi)>=0).all()
 for _ in range(50):
  mid=(lo+hi)/2
  below=fn(mid)<0
  lo=t.where(below,mid,lo)
  hi=t.where(below,hi,mid)
 return (lo+hi)/2
def ref(x):return x[::size].repeat_interleave(size,0)
def cosine(a,b,wt=1.):
 return (a*b*wt).sum(1)/(((a*a*wt).sum(1)*(b*b*wt).sum(1)).sqrt())
@t.no_grad()
def first(w0,w,x,wt):
 n=flag('Hn Rn Hp Rp')
 g=flag('Rg')
 e=flag('He Re Me Sx Hx Rx Mx')
 target=ref(w[:,80:]).tanh()
 scale=t.ones(len(w))
 def bend(s):
  return (L[n,0]*(w[n,80:]*s[:,None]).tanh()).norm(dim=1)-target[n].norm(dim=1)
 scale[n]=root(bend,t.full((int(n.sum()),),4.))
 assert scale[n].max()<=4.
 w[n,80:]*=scale[n,None]
 base=margin(w0,x)
 desired=ref(margin(w,x)-base)
 def gap(s):
  z=w0[g]+s[:,None]*(w[g]-w0[g])
  return ((margin(z,x,L[g],M[g])-base[g]).square()-desired[g].square())@wt
 scale[g]=root(gap,t.ones(6))
 w[g]=w0[g]+scale[g,None]*(w[g]-w0[g])
 w[e,:72]=ref(w[:,:72])[e]
 w[e,80:]=t.atanh(target[e]/L[e,0])
 w[e,72:80]=ref(w[:,72:80])[e]-M[e,0]*w[e,80:].tanh()
 return scale
@t.no_grad()
def diagnostics(w0,w,x,wt,cube,scale):
 delta=margin(w,x)-margin(w0,x)
 full=margin(w,cube[0])-margin(w0,cube[0])
 b=L[:,0]*w[:,80:].tanh()
 def measures(d,weight):
  ratio=(((d.square())*weight).sum(1)/((ref(d).square())*weight).sum(1)).sqrt()
  return [ratio,cosine(d,ref(d),weight),(d-ref(d)).abs().amax(1)]
 raw=measures(b,1.)+measures(delta,wt)+measures(full,1.)
 assert (raw[0][flag('Hn Rn Hp Rp')]-1).abs().max()<1e-10
 assert (raw[3][flag('Rg')]-1).abs().max()<1e-10
 exact=flag('He Re Me Sx Hx Rx Mx')
 assert all(raw[k][exact].max()<1e-10 for k in (2,5,8))
 return t.stack([scale,*raw],1).numpy()
def train(j):
 x,y,weights,cube=panel(j)
 w=create(j)
 w0=w.detach().clone()
 m=t.zeros_like(w);v=t.zeros_like(w)
 epochs=t.zeros(len(w),1)
 snapshots=[]
 restart=flag('Sx Hx Rx Mx')
 persistent=flag('Hp Rp')
 for epoch in range(129):
  if epoch in times:snapshots.append(w.detach().clone())
  if epoch==128:break
  w.grad=None
  loss=risk(w,x,y,weights)
  loss.sum().backward()
  with t.no_grad():
   if epoch==0:
    first_grad=w.grad.clone();first_loss=loss.clone()
   epochs+=1
   m.mul_(.9).add_(w.grad,alpha=.1)
   v.mul_(.999).addcmul_(w.grad,w.grad,value=.001)
   step=.03*(m/(1-.9**epochs))/((v/(1-.999**epochs)).sqrt()+1e-8)
   if epoch>0:step[persistent,80:]*=scale[persistent,None]
   w-=step
   if epoch==0:
    scale=first(w0,w,x,weights)
    m[restart]=0;v[restart]=0;epochs[restart]=0
 vals=np.stack([measure(z,cube) for z in snapshots])
 obs=diagnostics(w0,snapshots[1],x,weights,cube,scale)
 with open(f'states/{j}.npz','xb') as f:
  np.savez_compressed(f,theta=t.stack(snapshots).numpy(),gradient=first_grad.numpy(),loss=first_loss.numpy(),scale=scale.numpy())
 return vals.reshape(len(times),6,size,5),obs
def contrasts(V):
 info=[];values=[]
 for t0 in (32,128):
  z={k:y for k,y in zip(names,V[:,times.index(t0),:,:,0].mean(1).T)}
  pairs='S-R S-Rn S-Rg S-Re Sx-Rx S-Rp Rn-R Rg-R Re-R Rp-R Rp-Rn Hn-Rn Hp-Rp S-Hp'.split()
  d={k:z[k.split('-')[0]]-z[k.split('-')[1]] for k in pairs}
  s,h,r,m=[z[k+'x'] for k in 'SHRM']
  l=(s-h+m-r)/2;u=(h-r+s-m)/2
  d.update({'L':l,'Z':u,'L-Z':l-u,'interaction':s-h-m+r})
  for name,v in d.items():values.append(v);info.append(dict(step=t0,contrast=name))
 X=np.stack(values,axis=1)
 assert X.shape==(24,36)
 draws=np.random.default_rng(740500).multinomial(24,np.ones(24)/24,size=60000)@X/24
 lo,hi=np.quantile(draws,[.025/36,1-.025/36],axis=0)
 for i,row in enumerate(info):
  v=X[:,i];p=v.mean();pos=int((v>0).sum());neg=int((v<0).sum());omit=(v.sum()-v)/23
  row.update(estimate=p,lower=lo[i],upper=hi[i],positive_blocks=pos,negative_blocks=neg,delete_min=omit.min(),delete_max=omit.max(),positive_pass=bool(p>=.05 and lo[i]>0 and pos>=18),negative_pass=bool(p<=-.05 and hi[i]<0 and neg>=18),within_margin=bool(lo[i]>-.05 and hi[i]<.05))
 save('contrasts',info)
if __name__=='__main__':
 verify()
 Path('states').mkdir()
 stats=[];matches=[];rows=[]
 fields=['key','nll','unseen','product_share','bend_rms']
 obs=['rate_factor']+[prefix+'_'+x for prefix in ['bend','train','cube'] for x in ['ratio','cosine','max_error']]
 for j in range(24):
  a,o=train(j)
  stats.append(a)
  assert np.isfinite(a).all() and np.isfinite(o).all()
  for i in range(6):
   for k,name in enumerate(names):
    row=dict(block=j,start=740300+j*6+i,arm=name)
    matches.append(dict(**row,**dict(zip(obs,o[i*size+k]))))
    for it,step in enumerate(times):
     rows.append(dict(**row,step=step,**dict(zip(fields,a[it,i,k]))))
  print('verified fit',j,flush=True)
 V=np.stack(stats)
 save('starts',rows);save('matches',matches)
 ave=V.mean(2)
 save('blocks',[dict(block=j,step=step,arm=n,**dict(zip(fields,ave[j,it,k]))) for j in range(24) for it,step in enumerate(times) for k,n in enumerate(names)])
 save('curve',[dict(step=step,arm=n,**dict(zip(fields,ave[:,it,k].mean(0)))) for it,step in enumerate(times) for k,n in enumerate(names)])
 save('summary',[dict(arm=n,**{f:np.mean([r[f] for r in matches if r['arm']==n]) for f in obs},**{f+'_'+str(step):ave[:,times.index(step),k,q].mean() for q,f in enumerate(fields) for step in (32,128)}) for k,n in enumerate(names)])
 contrasts(V)
