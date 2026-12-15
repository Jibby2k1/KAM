from decoder import Decoder,digest,t,nn,f,math
import numpy as np,sys,time
def projections(seed,arm,layer):
 rng=np.random.default_rng(8200000+seed*3+layer)
 a,b=rng.uniform(-np.pi,np.pi,(2,3,16))
 if arm=='P':a.fill(np.pi/4)
 if arm=='X':a.fill(0.)
 if arm!='I':b=a-np.pi/2
 angles=np.stack([a,b],-1)
 val=np.zeros((3,16,10),np.float32)
 val[:,:,:4]=(np.sqrt(2)*np.stack([np.cos(angles),np.sin(angles)],-1)).reshape(3,16,4)
 return val
def score(layer,q,k,edit):
 z=q
 if layer.arm!='D' and edit!='remove':
  c=layer.curve
  if edit=='rotate':c=c.roll(1,1)
  a,b,d,e,u,v,r,s,h,i=[x[None,:,None,:] for x in c.unbind(-1)]
  x,y=q[...,::2],q[...,1::2]
  l=a*x+b*y+u
  m=d*x+e*y+v
  if layer.arm=='T':l,m=l*l.tanh(),m*m.tanh()
  elif layer.arm!='L':l,m=l.abs(),m.abs()
  z=q+t.stack([r*l+s*m,h*l+i*m],-1).flatten(-2)
 return (z@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 def logits(edit):return score(self,q,k,edit).masked_fill(self.future[:l,:l],-t.inf)
 z=logits(self.edit);a=z.softmax(-1)
 if not self.training:
  self.entropy=-(a*a.clamp_min(1e-30).log()).sum(-1).mean((1,2))
  if self.edit=='native' and self.arm in 'OIPXTL':
   self.flips=t.stack([(logits(e).argmax(-1)!=z.argmax(-1)).float().mean((1,2)) for e in ['remove','rotate']],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(seed,arm,dev):
 t.manual_seed(seed)
 m=Decoder().to(dev)
 for idx,h in enumerate(m.body[:2]):
  h.forward=attention.__get__(h);h.arm=arm;h.edit='native'
  if arm not in 'DR':h.curve=nn.Parameter(t.as_tensor(projections(seed,arm,idx),device=dev))
 return m
@t.no_grad()
def evaluate(m,v,edit):
 m.eval()
 for h in m.body[:2]:h.edit=edit
 result=[];flips=[]
 for u in v.split(16):
  z=m(u[:,:-1])[0]
  a=f.cross_entropy(z.flatten(0,1),u[:,1:].flatten(),reduction='none').reshape(len(u),-1)
  r=(z.argmax(-1)==u[:,1:]).float().mean(1)
  result.append(t.stack([a.mean(1),r,*[b.entropy for b in m.body[:2]]],1))
  if edit=='native' and m.body[0].arm in 'OIPXTL':flips.append(t.stack([b.flips for b in m.body[:2]],1))
 return t.cat(result).cpu().numpy(),t.cat(flips).cpu().numpy() if flips else None
def run(j,gpu=True):
 dev='cuda' if gpu else 'cpu'
 if gpu:assert t.cuda.device_count()==1 and 'L4' in t.cuda.get_device_name(0)
 t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 i,side=divmod(j,2);seed=71000+i
 x,y,k=[t.as_tensor(np.load(name+'.npy'),device=dev,dtype=t.long) for name in ['transfer','articles','fresh']]
 rng=np.random.default_rng(seed)
 idx=np.concatenate([rng.permutation(len(x)) for _ in range(4)])
 stream=x[idx].split(32) if gpu else x[:6].split(2)
 out={'order':idx}
 for arm in ['OIL','PXT'][side]:
  m=make(seed,arm,dev);opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  out[arm+'size']=sum(v.numel() for v in m.parameters())
  out[arm+'init']=digest([p for n,p in m.named_parameters() if 'curve' not in n])
  if arm not in 'DR':
   with t.no_grad():
    ref=make(seed,'D',dev)
    assert t.equal(ref(x[:2,:-1])[0],m(x[:2,:-1])[0])
  paths=[];losses=[]
  def save():
   if arm not in 'DR':paths.append(t.stack([h.curve.detach() for h in m.body[:2]]))
  save()
  if gpu:t.cuda.synchronize()
  start=time.perf_counter()
  for step,u in enumerate(stream,1):
   opt.param_groups[0]['lr']=.002*step/32 if step<=32 else .0011+.0009*math.cos(math.pi*(step-32)/480)
   opt.zero_grad(set_to_none=True)
   z=m(u[:,:-1])[0];loss=f.cross_entropy(z.flatten(0,1),u[:,1:].flatten())
   loss.backward()
   if step==1:
    for layer in m.body[:2]:
     g=layer.curve.grad
     assert g[...,:6].count_nonzero()==0 and g[...,6:].abs().sum()>0
   nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   losses.append(loss.detach())
   if step in (1,32,128,256,512) or not gpu:save()
  if gpu:t.cuda.synchronize()
  out[arm+'time']=time.perf_counter()-start
  out[arm+'loss']=t.stack(losses).cpu().numpy()
  if paths:out[arm+'path']=t.stack(paths).cpu().numpy()
  out[arm+'end']=digest(m.parameters())
  for label,w in [('abstract',y),('kube',k)]:
   for e in (['native','remove','rotate','restore'] if arm in 'OIPXTL' else ['native']):
    a,b=evaluate(m,w if gpu else w[:3],e)
    if e=='restore':np.testing.assert_array_equal(a,out[arm+label+'native'])
    else:out[arm+label+e]=a
    if b is not None:out[arm+label+'flip']=b
  assert out[arm+'end']==digest(m.parameters())
  print(j,arm,'ok',flush=True)
 if gpu:
  with open(f'state-{j}.npz','xb') as f0:np.savez_compressed(f0,**out)
 return out
if __name__=='__main__':run(int(sys.argv[1]))
