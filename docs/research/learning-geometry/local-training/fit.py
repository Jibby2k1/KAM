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
 import copy
 arm='DO'[side]
 out={'order':idx}
 def flat(xs):return t.cat([p.detach().flatten() for p in xs])
 def ce(z):return f.cross_entropy(z.flatten(0,1),target)
 def cos(a,b):return f.cosine_similarity(a.double(),b.double(),dim=0)
 for name in ['F','JC','LC','SC','JI','LI','SI']:
  m=make(seed,arm,dev)
  out[name+'init']=digest([p for n,p in m.named_parameters() if 'curve' not in n])
  aux=nn.Sequential(copy.deepcopy(m.body[2]),copy.deepcopy(m.vocab)).cpu()
  if name.endswith('I'):
   t.manual_seed(seed+920000);aux[1].reset_parameters()
  aux.to(dev)
  out[name+'aux']=digest(aux.parameters())
  first=list(m.body[0].parameters())
  low=first+[m.pos,m.embed.weight]+(list(aux.parameters()) if name!='F' else [])
  high=list(m.body[1:].parameters())+list(m.vocab.parameters())
  params=low+high
  opt=t.optim.AdamW(params,lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  perm=t.randperm(2046,generator=t.Generator().manual_seed(seed+710000)).to(dev)
  losses=[];trace=[]
  half=256 if gpu else 2
  if gpu:t.cuda.synchronize()
  start=time.perf_counter()
  for step,u in enumerate(x[idx].split(32) if gpu else x[idx[:8]].split(2),1):
   opt.param_groups[0]['lr']=.002*step/32 if step<=32 else .0011+.0009*math.cos(math.pi*(step-32)/480)
   opt.zero_grad(set_to_none=True)
   target=u[:,1:].flatten()
   h=m.body[0](m.embed(u[:,:-1])+m.pos[:u.size(1)-1])
   detached=name.startswith('L') or (name.startswith('S') and step<=half)
   def top(h):return m.vocab(m.body[2](m.body[1](h)))
   z=top(h.detach() if detached else h)
   last=ce(z)
   losses.append(last.detach())
   obj=last
   if name!='F':
    logits=aux(h);local=ce(logits);obj=last+local
   track=name!='F' and (not gpu or step in (1,32,128,256,257,512))
   if track:
    direct=top(h) if detached else z
    assert t.equal(direct,z)
    final=ce(direct)
    def grad(o,ps):return t.autograd.grad(o,ps,retain_graph=True)
    fa=flat(grad(final,first));la=flat(grad(local,first));sham=flat(grad(ce(logits.index_select(-1,perm)),first))
    old=flat(first)
    sl,shadow=copy.deepcopy((low,opt))
    for p,g in zip(sl,grad(final+local,low)):p.grad=g.detach().clone()
    nn.utils.clip_grad_norm_(sl,1.,error_if_nonfinite=True)
    shadow.step()
    counter=flat(sl[:len(first)])-old
    del sl,shadow
   obj.backward()
   for group in (low,high):nn.utils.clip_grad_norm_(group,1.,error_if_nonfinite=True)
   opt.step()
   if track:
    actual=flat(first)-old
    if not detached:assert t.equal(actual,counter)
    trace.append(t.stack([cos(fa,la),cos(fa,sham),fa.norm(),la.norm(),cos(actual,counter),actual.norm(),counter.norm()]))
   if step==half:out[name+'mid']=digest(params+[opt.state[p][k] for p in params for k in ('exp_avg','exp_avg_sq','step')])
  if gpu:t.cuda.synchronize()
  out[name+'time']=time.perf_counter()-start
  out[name+'loss']=t.stack(losses).cpu().numpy()
  if trace:out[name+'trace']=t.stack(trace).cpu().numpy()
  out[name+'end']=digest(m.parameters())
  for label,w in [('abstract',y),('kube',k)]:
   out[name+label]=evaluate(m,w if gpu else w[:3],'native')[0]
  assert out[name+'end']==digest(m.parameters())
  print(j,name,'ok',flush=True)
 if gpu:
  with open(f'state-{j}.npz','xb') as f0:np.savez_compressed(f0,**out)
 return out
if __name__=='__main__':run(int(sys.argv[1]))
