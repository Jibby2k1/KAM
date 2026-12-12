from pilot import *
def train(seed):
 dev='cuda'
 x=t.tensor(np.load(root/'Sfit.npz')['x'][np.random.default_rng(seed).permutation(16384)],device=dev,dtype=t.long)
 out={}
 for label in ['identity','mapped','partial']:
  native=label=='identity'
  net=make('mid' if native else 'radial',seed,dev)
  state=[]
  for name,p in net.named_parameters():
   d=t.ones_like(p)
   if not native and '.qkv.' in name:
    r=math.sqrt(.5)
    z=p.data.reshape(3,3,-1)
    z[0].div_(r);z[1].mul_(r)
    d.chunk(3,0)[0].fill_(1/r);d.chunk(3,0)[1].fill_(r)
   state.append((p,d,t.zeros_like(p),t.zeros_like(p)))
  out[label+'init']=np.array(digest(net.parameters()))
  losses=[];norms=[]
  for j in range(512):
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   a=x[j*32:j*32+32]
   y=net(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   net.zero_grad(set_to_none=True);loss.backward()
   losses.append(loss.detach())
   with t.no_grad():
    norm=t.linalg.vector_norm(t.stack([t.linalg.vector_norm(p.grad*d if label!='partial' else p.grad) for p,d,_,_ in state]))
    factor=(1/(norm+1e-6)).clamp(max=1)
    norms.append(norm)
    for p,d,m,v in state:
     g=p.grad*factor
     m.lerp_(g,.1);v.mul_(.95).addcmul_(g,g,value=.05)
     p.mul_(1-lr*.01)
     denom=v.sqrt()/math.sqrt(1-.95**(j+1))+1e-8/d
     p.add_(-lr*d*m/(1-.9**(j+1))/denom)
  out[label]=evaluate(net,dev)
  out[label+'loss']=t.stack(losses).cpu().numpy()
  out[label+'norm']=t.stack(norms).cpu().numpy()
  print(seed,label,digest(net.parameters()),flush=True)
 np.savez_compressed(f'map{seed}.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 check('cuda');train(int(sys.argv[1]))
