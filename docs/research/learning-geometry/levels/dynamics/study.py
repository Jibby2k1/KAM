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
names='HRSM'
times=[0,1,4,8,16,24,32,48,64,96,128]
L=t.tensor([.5,.5,1.,1.]).repeat(6)[:,None,None]
M=t.tensor([0.,.5,0.,.5]).repeat(6)[:,None,None]
def verify():
 for f in ['LOCK.sha','CODE.sha']:
  for line in Path(f).read_text().splitlines():
   digest,name=line.split()
   assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
def save(name,d):
 with open(name+'.csv','x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
def panel(j):
 rng=np.random.default_rng(71000+j)
 sign=lambda *s:2*rng.integers(2,size=s)-1
 T=sign(96,1);A=sign(96,16);B=sign(96,16)
 U=A*B
 pos=np.array([(1,*z) for z in itertools.product([-1,1],repeat=4)])
 sub=pos[np.random.default_rng(71100+j).permutation(16)[4:]]
 bank=np.vstack([sub,-sub])
 noise=bank[rng.integers(24,size=A.shape)]
 assert len(np.unique(noise.reshape(-1,5),axis=0))==24
 C=U*np.where(rng.random(A.shape)<.875,1,-1)
 obs=np.where(rng.random((*A.shape,2))<.8,1,-1)*(T*U)[...,None]*[1,-1]
 target=.5+.25*T*(obs[:,:,0]-obs[:,:,1])
 raw=np.concatenate([A[...,None],B[...,None],C[...,None],noise],2).reshape(-1,8)
 Q,R=np.linalg.qr(np.random.default_rng(71200+j).standard_normal((8,8)))
 Q=Q*np.sign(R.diagonal())
 def rotate(a):
  x=np.stack([a,a*[1,-1,-1,-1,-1,-1,-1,-1]],axis=1)@Q
  return t.tensor(np.column_stack([x.reshape(-1,8),np.ones(2*len(a))]))
 all_x=np.array(list(itertools.product([-1,1],repeat=8)))
 u=t.tensor(all_x[:,0]*all_x[:,1],dtype=t.float64)
 mass=t.tensor(np.where(all_x[:,2]==u.numpy(),1.,7.)/1024)
 hold=t.tensor([not np.any((row[3:]==bank).all(1)) for row in all_x])
 assert hold.sum()==64 and mass[hold].sum()==.25 and mass.sum()==1.
 return rotate(raw),t.tensor(target.ravel()),(rotate(all_x),u,mass,hold)
def create(j):
 params=[]
 for i in range(6):
  rng=np.random.default_rng(71300+6*j+i)
  params.extend([np.r_[rng.standard_normal((9,8)).ravel()/3,.15*rng.standard_normal(8),np.zeros(8)]]*4)
 return t.tensor(np.stack(params),requires_grad=True)
def margin(w,x):
 z=x@w[:,:72].reshape(-1,9,8)
 h=L*z.abs()+M*z
 g=(z*w[:,None,72:80]+h*w[:,None,80:].tanh()).sum(2).reshape(24,-1,2)/math.sqrt(8.)
 return g[:,:,0]-g[:,:,1]
def risk(w,x,y):
 p=.2+.6*margin(w,x).sigmoid()
 return -(y*p.log()+(1-y)*t.log1p(-p)).mean(1)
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
def train(j):
 x,y,cube=panel(j)
 w=create(j);opt=t.optim.Adam([w],lr=.03,foreach=False)
 metrics=[];states=[];rows=[]
 for epoch in range(129):
  if epoch in times:
   states.append(w.detach().numpy().copy())
   metrics.append(measure(w,cube))
  if epoch==128:break
  opt.zero_grad()
  loss=risk(w,x,y)
  loss.sum().backward()
  if epoch==0:
   grad=w.grad.detach().clone()
   first=loss.detach().numpy()
   base=grad[2::4,80:].repeat_interleave(4,0)
   assert t.max(t.abs(grad[:,80:]-L[:,0]*base-M[:,0]*grad[:,72:80]))<1e-12
   signs=(grad[:,80:].sign()!=base.sign()).double().mean(1).numpy()
  opt.step()
 for k,e in enumerate(times):
  for i,(key,nll,unseen,energy,strength) in enumerate(metrics[k]):
   rows.append(dict(block=j,start=71300+6*j+i//4,arm=names[i%4],step=e,key=key,nll=nll,unseen=unseen,product_share=energy,nonlinear_rms=strength,first_sign_disagreement=signs[i]))
 with open('states/'+str(j)+'.npz','xb') as f:
  np.savez_compressed(f,theta=states,first=first,gradient=grad.numpy())
 return rows,np.stack(metrics).reshape(len(times),6,4,5)
def contrast(all_measures):
 info=[];values=[]
 for step in (32,128):
  h,r,s,m=all_measures[:,times.index(step),:,:,0].mean(1).T
  l=(s-h+m-r)/2;z=(h-r+s-m)/2
  for label,d in zip(['S-H','M-R','H-R','S-M','L','Z','S-R','L-Z','interaction'],[s-h,m-r,h-r,s-m,l,z,s-r,l-z,s-h-m+r]):
   values.append(d)
   info.append(dict(step=step,contrast=label))
 X=np.stack(values,axis=1)
 assert X.shape==(24,18)
 rng=np.random.default_rng(71500)
 draws=rng.multinomial(24,np.ones(24)/24,size=60000)@X/24
 lo,hi=np.quantile(draws,[.025/18,1-.025/18],axis=0)
 for i,row in enumerate(info):
  v=X[:,i];p=v.mean();pos=int((v>0).sum());neg=int((v<0).sum());omit=(v.sum()-v)/23
  row.update(estimate=p,lower=lo[i],upper=hi[i],positive_blocks=pos,negative_blocks=neg,delete_min=omit.min(),delete_max=omit.max(),positive_pass=bool(p>=.05 and lo[i]>0 and pos>=18),negative_pass=bool(p<=-.05 and hi[i]<0 and neg>=18),within_margin=bool(lo[i]>-.05 and hi[i]<.05))
 save('contrasts',info)
def main():
 verify()
 Path('states').mkdir()
 records=[];table=[]
 for j in range(24):
  r,v=train(j)
  records.extend(r);table.append(v)
  print('finished block',j,flush=True)
 T=np.stack(table)
 assert np.isfinite(T).all()
 save('starts',records)
 fields=['key','nll','unseen','product_share','nonlinear_rms']
 mean=T.mean(2)
 save('blocks',[dict(block=j,step=e,arm=a,**dict(zip(fields,mean[j,k,i]))) for j in range(24) for k,e in enumerate(times) for i,a in enumerate(names)])
 save('curve',[dict(step=e,arm=a,**dict(zip(fields,mean[:,k,i].mean(0))),key_min=mean[:,k,i,0].min(),key_max=mean[:,k,i,0].max()) for k,e in enumerate(times) for i,a in enumerate(names)])
 contrast(T)
if __name__=='__main__':main()
