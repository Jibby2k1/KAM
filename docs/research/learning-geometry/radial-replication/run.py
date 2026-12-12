from train import Block,make,t,math,F,np,sys,digest

def conditional(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 g=((q*self.gw[None,:,None,:]).sum(-1)+self.gb[None,:,None]).tanh()
 self.saved=g.detach()
 if self.override is not None:g=self.override[None,:,None].expand_as(g)
 cost=k.square().sum(-1)*.5 if self.arm=='cost' else k.sum(-1)/math.sqrt(6.)
 z=(q@k.transpose(-1,-2)-g.unsqueeze(-1)*cost.unsqueeze(-2))/math.sqrt(d//3)
 a=z.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)

def create(arm,seed,dev):
 m=make(arm if arm in ('dot','radial') else 'dot',seed,dev)
 if arm in ('cost','projection'):
  for h in m.body[:2]:
   h.gw=t.nn.Parameter(t.zeros(3,32,device=dev));h.gb=t.nn.Parameter(t.zeros(3,device=dev))
   h.arm=arm;h.override=None;h.forward=conditional.__get__(h,Block)
 return m

@t.no_grad()
def check(seed,dev):
 x=t.arange(60,device=dev).reshape(2,30)
 base=create('dot',seed,dev)(x)[0]
 for arm in ['dot','radial','cost','projection']:
  m=create(arm,seed,dev)
  assert sum(p.numel() for p in m.parameters())==635742+198*(arm in ('cost','projection'))
  y=m(x)[0]
  if arm!='radial':t.testing.assert_close(y,base,rtol=0,atol=0)
  if arm in ('cost','projection'):
   for h in m.body[:2]:h.gw.fill_(.1);h.gb.fill_(-.1)
  v=x.clone();v[:,15:]+=1
  t.testing.assert_close(m(x)[0][:,:15],m(v)[0][:,:15],rtol=0,atol=0)
 print('causal and initial checks passed',seed,flush=True)

def main(seed,pair):
 dev='cuda'
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 check(seed,dev)
 fit,held=[t.tensor(np.load(n+'.npy'),device=dev,dtype=t.long) for n in ('fit','held')]
 assert fit.shape==(16384,151) and held.shape==(4096,151)
 perm=t.tensor(np.random.default_rng(641227).permutation(16384),device=dev)
 out={}
 for arm in [('dot','radial'),('cost','projection')][pair]:
  m=create(arm,seed,dev); gated=pair==1
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  @t.no_grad()
  def evaluate(override=None):
   if gated:
    for i,h in enumerate(m.body[:2]):h.override=None if override is None else override[i]
   losses=[]
   for w in held.split(32):
    z=m(w[:,:-1])[0]
    losses.append(F.cross_entropy(z.double().flatten(0,1),w[:,1:].flatten(),reduction='none').reshape(len(w),-1).mean(1))
   return t.cat(losses)
  @t.no_grad()
  def moments():
   gs=[]
   for w in fit[:512].split(32):
    m(w[:,:-1])
    gs.append(t.stack([h.saved for h in m.body[:2]]).permute(0,2,1,3).flatten(2))
   g=t.cat(gs,2).double()
   return t.stack([g.mean(2),g.std(2,unbiased=False),(g>0).double().mean(2)],-1)
  trainloss=[];stats=[]
  for j in range(513):
   if gated and j in (0,16,32,64,128,256,384,512):stats.append(moments())
   if j in (0,128,256,512):
    print(arm,j,digest(m.parameters()),flush=True)
    if j:
     native=evaluate()
     out[arm+str(j)]=native.cpu().numpy()
   if j==512:break
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   w=fit[perm[32*j:32*(j+1)]]
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   trainloss.append(loss.detach())
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  out[arm+'train']=t.stack(trainloss).cpu().numpy()
  if gated:
   out[arm+'stats']=t.stack(stats).cpu().numpy()
   mean=stats[-1][...,0].float()
   out[arm+'zero']=evaluate(t.zeros_like(mean)).cpu().numpy()
   out[arm+'mean']=evaluate(mean).cpu().numpy()
   assert t.equal(evaluate(),native)
 assert all(np.isfinite(x).all() for x in out.values())
 np.savez_compressed(f'pair{pair}_{seed}.npz',**out)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
