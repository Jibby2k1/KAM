from train import *
def load(k,n,dev):
 prefix='' if n=='joss' else '../xbyte-neural-v1/'
 f=np.load(prefix+k+n+'.npz')
 return (t.tensor(f['x'],device=dev,dtype=t.long),t.tensor(np.load(k+n+'vote.npz')['v'],device=dev),t.tensor(f['start'],device=dev))
def ratio(logits,labels,head):
 # log probability of observed first byte, summed over all compatible tokens
 mask=head[None,:]==head[labels][:,None]
 return logits.masked_fill(~mask,-t.inf).logsumexp(1)-logits.logsumexp(1)
def saving(logp,v,g):
 # Avoid log(0) at both gate extremes.
 return t.logaddexp(F.logsigmoid(-g),F.logsigmoid(g)+v.log()-logp)
def gate(arm,h,layer):
 if arm in ['raw','fixed']:return h.new_full(h.shape[:-1],math.log(3/7))
 return layer(h).squeeze(-1)
def test(dev):
 check(dev)
 t.manual_seed(71)
 head=t.tensor([0,1,1,2,2,2],device=dev)
 y=t.arange(6,device=dev)
 z=t.randn(6,device=dev,dtype=t.double,requires_grad=True)
 g=t.tensor(.4,device=dev,dtype=t.double,requires_grad=True)
 v=t.tensor([0.,.7,.3],device=dev,dtype=t.double)
 l=ratio(z.expand(6,-1),y,head)
 s=saving(l,v[head],g)
 p=z.softmax(0)
 q=p*s.exp()
 marginal=t.stack([p[head==j].sum() for j in range(3)])
 expected=p*((1-g.sigmoid())+g.sigmoid()*v[head]/marginal[head])
 t.testing.assert_close(q,expected,atol=1e-12,rtol=0)
 t.testing.assert_close(q.sum(),q.new_tensor(1.))
 for a,b in zip(t.autograd.grad(q.log().sum(),(z,g),retain_graph=True),t.autograd.grad(expected.log().sum(),(z,g))):
  t.testing.assert_close(a,b,atol=1e-11,rtol=0)
 print('probabilities and gradients passed',flush=True)
@t.no_grad()
def measure(net,layer,arm,head,data):
 x,v,start=data
 ans=[]
 for lo in range(0,len(x),32):
  a=x[lo:lo+32];w=v[lo:lo+32];y=a[:,1:]
  logits,h=net(a[:,:-1].clamp_min(0))
  valid=(y>=0)&(t.arange(1,a.size(1),device=a.device)>=start[lo:lo+32,None])
  act=valid&(w[:,:,0]>0)
  c=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').reshape_as(y).double()
  p=ratio(logits[act].double(),y[act],head)
  g=gate(arm,h[act],layer).double()
  def fill(val):
   d=t.zeros_like(c);d[act]=val;return d
  hit=fill(saving(p,w[:,:,1][act].double(),g))
  sham=fill(saving(p,w[:,:,2][act].double(),g))
  use=t.zeros_like(c) if arm=='raw' else sham if arm=='sham' else hit
  ans.append(t.stack([(valid*c-use).sum(1),(valid*c).sum(1),hit.sum(1),sham.sum(1),((valid&~act)*c).sum(1),act.sum(1),fill(g.sigmoid()).sum(1)],1).cpu().numpy())
 return np.vstack(ans)
def runpointer(k,seed):
 dev='cuda';test(dev)
 head=t.tensor(first(k),device=dev)
 order=np.random.default_rng(seed).permutation(16384)
 x,v,_=load(k,'fit',dev);x=x[order];v=v[order]
 ref=json.load(open('../xbyte-neural-v1/'+k+str(seed)+'.json'))
 data={n:load(k,n,dev) for n in panels+['joss']}
 out={};meta={}
 for q in ('dot','radial'):
  for arm in ('raw','fixed','learn','sham'):
   key=q+arm
   net=make(q,seed,dev)
   layer=t.nn.Linear(96,1,device=dev)
   t.nn.init.zeros_(layer.weight);t.nn.init.constant_(layer.bias,math.log(3/7))
   assert digest(net.parameters())==ref['hashes'][q][0]
   params=list(net.parameters())+(list(layer.parameters()) if arm in ['learn','sham'] else [])
   opt=t.optim.AdamW(params,lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
   hist=[]
   for j in range(512):
    opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
    a=x[32*j:32*j+32];z=v[32*j:32*j+32];y=a[:,1:]
    logits,h=net(a[:,:-1].clamp_min(0))
    loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1)
    if arm!='raw':
     active=z[:,:,0].bool()
     g=gate(arm,h[active],layer)
     p=ratio(logits[active],y[active],head)
     d=saving(p,z[:,:,2 if arm=='sham' else 1][active],g)
     loss=loss-d.sum()/(y>=0).sum()
     hist.append(t.stack([loss.detach(),g.detach().sigmoid().mean(),d.detach().mean()]))
    opt.zero_grad(set_to_none=True);loss.backward()
    t.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
   if hist:out[key+'trace']=t.stack(hist).cpu().numpy()
   if arm=='raw':assert digest(net.parameters())==ref['hashes'][q][-1]
   meta[key]=digest(params)
   for n,b in data.items():out[key+n]=measure(net,layer,arm,head,b)
   print(k,seed,key,flush=True)
 assert all(np.isfinite(a).all() for a in out.values())
 name='res'+k+str(seed)
 np.savez_compressed(name+'.npz',**out)
 Path(name+'.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],gpu=t.cuda.get_device_name(),torch=str(t.__version__),hashes=meta)))
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 if len(sys.argv)==1:test('cpu')
 else:runpointer(sys.argv[1],int(sys.argv[2]))
