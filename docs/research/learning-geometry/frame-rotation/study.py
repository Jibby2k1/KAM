import numpy as np,torch as t,math
t.set_num_threads(2);t.set_default_dtype(t.float64)
def rot(theta):
 a,b=math.cos(theta),math.sin(theta)
 return t.tensor([[a,b],[-b,a]])
def turn(w,R):
 v=w.clone()
 for j in (0,5,8):v[:,j:j+2]=w[:,j:j+2]@R
 return v
def inputs(m):
 a,b=m.unbind(1)
 x=(a[:,:,None]*t.tensor([1.,1.,-1.,-1.])).flatten(1)
 y=(b[:,:,None]*t.tensor([1.,-1.,1.,-1.])).flatten(1)
 return t.stack((x,y),-1),(x*y).sign()
X,Y=inputs(t.stack([t.rand(2,64,generator=t.Generator().manual_seed(i)) for i in range(18001,18013)])*.32+.5)
X=X.repeat_interleave(32,0);Y=Y.repeat_interleave(32,0)
a,b=t.meshgrid(t.arange(10,101)/100,t.arange(10,101)/100,indexing='ij')
G,L=inputs(t.stack([a.flatten(),b.flatten()])[None])
def init(mode):
 w=t.stack([t.randn(11,generator=t.Generator().manual_seed(i)) for i in range(19001,19033)])*.15
 h=w[:,5:].view(-1,2,3)
 u=t.nn.functional.normalize(h[:,:,:2],dim=2)
 if mode=='X':u[:,0]=t.tensor([1.,0.])
 if mode=='P':u[:,0]=t.tensor([1.,1.])/math.sqrt(2)
 if mode!='I':u[:,1]=t.stack([u[:,0,1],-u[:,0,0]],1)
 h[:,:,2]=0;h[:,:,:2]=math.sqrt(2)*u
 return w.repeat(12,1)
def pred(w,x):
 def lin(i):return w[:,i:i+1]*x[:,:,0]+w[:,i+1:i+2]*x[:,:,1]+w[:,i+2:i+3]
 return lin(0)+w[:,3:4]*lin(5).abs()+w[:,4:5]*lin(8).abs()
def train(w,x,y,shared,check=False):
 w=w.detach().clone();paths=[w.clone()];m=t.zeros_like(w);v=m.clone()
 if check:
  ref=w.clone().requires_grad_();opt=t.optim.Adam([ref],lr=.05,foreach=False)
 for step in range(1,301):
  w.requires_grad_()
  loss=t.nn.functional.softplus(-y*pred(w,x)).mean(1).sum()
  g=t.autograd.grad(loss,w)[0];w=w.detach()
  m.lerp_(g,.1);v.mul_(.999).addcmul_(g,g,value=.001)
  if shared:
   for j in [0,5,8]:
    u=v[:,j:j+2];u.copy_(u.mean(1,keepdim=True).expand_as(u))
  w=w.addcdiv(m,v.sqrt().div_(math.sqrt(1-.999**step)).add_(1e-8),value=-.05/(1-.9**step))
  if check:
   opt.zero_grad()
   t.nn.functional.softplus(-y*pred(ref,x)).mean(1).sum().backward()
   opt.step()
   t.testing.assert_close(w,ref,rtol=1e-7,atol=1e-8)
  if step in [1,10,30,100,300]:paths.append(w.clone())
 return paths
def evaluate(w):
 margins=t.cat([pred(z,G) for z in w.split(16)])*L
 return (margins>0).reshape(len(w),-1,4).all(-1).double().mean(1),margins
def run():
 train(init('I')[:4],X[:4],Y[:4],False,True)
 print('Adam replay OK',flush=True)
 R=rot(math.pi/8)
 data={}
 for key in ['I','O','X','P']:
  w=init(key)
  t.testing.assert_close(pred(w,X),pred(turn(w,R),X@R),atol=1e-12,rtol=0)
  for shared in (False,True):
   tag=key+str(int(shared))
   a=train(w,X,Y,shared)
   b=[turn(z,R.T) for z in train(turn(w,R),X@R,Y,shared)]
   data[tag+'path']=t.stack([t.stack(a),t.stack(b)]).numpy()
   s,p=evaluate(a[-1]);q,r=evaluate(b[-1])
   metrics=[s,q,((p>0)!=(r>0)).double().mean(1),p.abs().amin(1),r.abs().amin(1)]
   for z in [a[-1],b[-1]]:metrics.append(t.nn.functional.softplus(-Y*pred(z,X)).mean(1))
   data[tag]=t.stack(metrics,-1).numpy().reshape(12,32,7)
   print(tag,'complete',flush=True)
 np.savez_compressed('raw.npz',**data)
if __name__=='__main__':run()
