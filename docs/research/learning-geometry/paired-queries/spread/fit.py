from decoder import Decoder,digest,t,nn,f,math
import numpy as np,sys,time
def score(layer,q,k,edit):
 z=q
 if layer.arm not in 'DR':
  a,b,c,d,e=layer.curve.unbind(0)
  a,b,c,d,e=[v[None,:,None] for v in (a,b,c,d,e)]
  z=q+a+b*q
  if edit in ('L','C'):
   intercept,i=layer.line
   base=z
  if edit=='rotate':c,d,e=[v.roll(1,-1) for v in (c,d,e)]
  if layer.arm=='A':z=z+c*q.roll(1,-1)+d*q.roll(2,-1)+e*q.roll(3,-1)
  elif edit!='remove':
   if layer.arm=='K':z=z+c*f.relu(q-e)+d*f.relu(q-e-1)
   else:
    h=f.relu if layer.arm=='S' else f.silu
    z=z+c*h(q+.75)+d*h(q)+e*h(q-.75)
  if edit=='L':z=intercept+i*q
  if edit=='C':z=base+(z-(intercept+i*q))
 u=z@k.transpose(-1,-2)
 if layer.arm=='R':u=u-.5*k.square().sum(-1).unsqueeze(-2)
 return u/math.sqrt(q.shape[-1])
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 def logits(edit):return score(self,q,k,edit).masked_fill(self.future[:l,:l],-t.inf)
 if self.edit in ('ND','DN'):
  original=logits('native' if self.edit=='ND' else 'remove')
  y=logits('remove' if self.edit=='ND' else 'native')
  valid=~self.future[:l,:l]
  def sd(original):
   v=original.double().masked_fill(~valid,0.)
   n=valid.sum(-1)[:,None]
   return (((v-v.sum(-1,True)/n)**2).masked_fill(~valid,0.).sum(-1,True)/n).sqrt()
  a,b0=sd(original),sd(y)
  ok=(a>0)&(b0>0)
  factor=t.where(ok,b0/a,1.)
  z=((original.double()-original.double().amax(-1,True))*factor).float()
  t.testing.assert_close(sd(z),t.where(ok,b0,a),rtol=1e-5,atol=2e-6)
  assert (factor>0).all() and t.isfinite(factor).all()
  assert (original.amax(-1,True)-original.gather(-1,z.argmax(-1,True))).max()<1e-5
  self.rate=t.stack([factor.mean((1,2,3)),(~ok[:,:,1:]).double().mean((1,2,3))],1)
 else:z=logits(self.edit)
 a=z.softmax(-1)
 if not self.training:
  self.entropy=-(a*a.clamp_min(1e-30).log()).sum(-1).mean((1,2))
  if self.edit=='native' and self.arm in 'SK':
   self.flips=t.stack([(logits(e).argmax(-1)!=z.argmax(-1)).float().mean((1,2)) for e in ['remove','rotate']],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(seed,arm,dev):
 t.manual_seed(seed)
 m=Decoder().to(dev)
 for h in m.body[:2]:
  h.forward=attention.__get__(h);h.arm=arm;h.edit='native'
  if arm not in 'DR':h.curve=nn.Parameter(t.zeros(5,3,32,device=dev))
 return m
@t.no_grad()
def evaluate(m,v,edit):
 m.eval()
 for i,h in enumerate(m.body[:2]):
  h.edit=('remove' if i==int(edit) else 'native') if edit in ('0','1') else edit
 result=[];flips=[]
 for u in v.split(16):
  z=m(u[:,:-1])[0]
  a=f.cross_entropy(z.flatten(0,1),u[:,1:].flatten(),reduction='none').reshape(len(u),-1)
  r=(z.argmax(-1)==u[:,1:]).float().mean(1)
  out=t.stack([a.mean(1),r,*[b.entropy for b in m.body[:2]]],1)
  lp=z.double().log_softmax(-1)
  ent=-(lp.exp()*lp).sum(-1).mean(1,keepdim=True)
  rate=t.cat([h.rate for h in m.body[:2]],1) if edit in ('ND','DN') else ent.new_zeros(len(u),4)
  result.append(t.cat([out.double(),ent,rate],1))
  if edit=='native' and m.body[0].arm in 'SK':flips.append(t.stack([b.flips for b in m.body[:2]],1))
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
 for arm in ['S','K'][side]:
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
   loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   losses.append(loss.detach())
   if step in (32,128,256,512) or not gpu:save()
  if gpu:t.cuda.synchronize()
  out[arm+'time']=time.perf_counter()-start
  out[arm+'loss']=t.stack(losses).cpu().numpy()
  if paths:out[arm+'path']=t.stack(paths).cpu().numpy()
  out[arm+'end']=digest(m.parameters())
  for h in m.body[:2]:
   a,b,c,d,e=h.curve.detach().double().cpu().numpy().reshape(5,96,1)
   grid=np.linspace(-2,2,121)
   basis=np.column_stack([np.ones(121),grid])
   y0=a+(1+b)*grid
   v=y0+(c*np.maximum(0,grid+.75)+d*np.maximum(0,grid)+e*np.maximum(0,grid-.75) if arm=='S' else c*np.maximum(0,grid-e)+d*np.maximum(0,grid-e-1))
   lin=v@np.linalg.pinv(basis).T
   residual=v-lin@basis.T
   assert abs(residual@basis).max()<1e-9
   np.testing.assert_allclose(y0+residual+lin@basis.T-y0,v,atol=1e-12,rtol=0)
   h.line=tuple(t.tensor(u.reshape(1,3,1,32),device=dev,dtype=t.float) for u in lin.T)
  for label,w in [('abstract',y),('kube',k)]:
   for e in (['native','remove','rotate','ND','DN','L','C','0','1','restore'] if arm in 'SK' else ['native']):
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
