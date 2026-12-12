from train import *
def changed(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=q@k.transpose(-1,-2)
 norm=.5*k.square().sum(-1)
 if self.mode=='aligned':z=z-norm[:, :, None, :]
 elif self.mode=='sham':
  p=t.arange(l,device=x.device);length=p[:,None]+1
  idx=(p[None,:]+length//2)%length
  z=z-norm[:,:,idx]
 else:assert self.mode=='off'
 a=(z/math.sqrt(d//3)).masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def runpatch(k,seed):
 dev='cuda';check(dev)
 label=k+str(seed)
 f=np.load(label+'.npz')
 meta=json.load(open(label+'.json'))
 order=np.random.default_rng(seed).permutation(16384)
 x=t.tensor(np.load(k+'fit.npz')['x'][order],device=dev,dtype=t.long)
 out={}
 for arm in ['dot','radial']:
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(512):
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   a=x[j*32:j*32+32]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
  assert digest(m.parameters())==meta['hashes'][arm][-1]
  for mode in ['off','aligned','sham']:
   for block in m.body:
    if isinstance(block,Block):
     block.mode=mode;block.forward=changed.__get__(block,Block)
   out[arm+mode]=evaluate(m,k,dev,True)
   if (arm,mode) in [('dot','off'),('radial','aligned')]:
    np.testing.assert_array_equal(out[arm+mode],f[arm+'512'])
  assert digest(m.parameters())==meta['hashes'][arm][-1]
 np.savez('patch'+label+'.npz',**out)
 print('exact replay',label,flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 runpatch(sys.argv[1],int(sys.argv[2]))
