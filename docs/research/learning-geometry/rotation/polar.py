import torch as t
@t.no_grad()
def project(c,ref,bits):
 assert len(bits)==3 and set(bits)<=set('01')
 c[...,4:6].zero_()
 if bits=='111':return
 if bits=='000':
  c[...,:4].copy_(ref[...,:4])
  return
 def rows(a):return a[...,:4].reshape(*a.shape[:-1],2,2).double()
 a,b=rows(ref),rows(c)
 n=a.norm(dim=-1,keepdim=True)
 u=a/n
 v=t.stack([-u[...,1],u[...,0]],-1)
 x=(u*b).sum(-1,keepdim=True)
 y=(v*b).sum(-1,keepdim=True)
 if not (x>0).all():raise ValueError('Out of local angular chart')
 theta=t.atan2(y,x)
 mean=theta.mean(-2,keepdim=True)
 delta=(mean if bits[1]=='1' else 0*mean)+(theta-mean if bits[2]=='1' else 0*theta)
 r=b.norm(dim=-1,keepdim=True) if bits[0]=='1' else n
 c[...,:4].copy_((r*(delta.cos()*u+delta.sin()*v)).flatten(-2))
