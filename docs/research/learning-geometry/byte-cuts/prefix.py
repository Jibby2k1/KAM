from train import *
def frame(n,dev):
 a,b=[np.load(p+n+'.npz') for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
 x=np.stack([a['x'],b['x']])
 eq=x[0]==x[1]
 valid=(np.arange(x.shape[-1])>=a['start'][:,None])&(x[0]>=0)
 valid[:,:4]=False
 valid[:,4:] &= np.lib.stride_tricks.sliding_window_view(eq,5,axis=1)[:,:,:4].all(2)
 valid[:,1:] &= (~eq[:,:-1]).cumsum(1)>0
 return t.tensor(x,device=dev,dtype=t.long),t.tensor(valid[:,1:],device=dev)
def hidden(m,x):
 z=x[:,:,:-1].flatten(0,1).clamp_min(0)
 return m.body[0](m.embed(z)+m.pos[:z.size(1)]).reshape(2,x.size(1),z.size(1),96)
def predict(m,h,qin,res,mask,arm):
 layer=m.body[1];b,l,d=h.shape
 def proj(z):
  return layer.qkv(layer.norm(z)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 q=proj(qin)[0];_,k,v=proj(h)
 z=q@k.transpose(-1,-2)
 if arm=='radial':z=z-.5*k.square().sum(-1).unsqueeze(-2)
 a=(z/math.sqrt(d//3)).masked_fill(layer.future[:l,:l],-t.inf).softmax(-1)
 y=res+layer.out((a@v).transpose(1,2).reshape(b,l,d))
 y=y[mask]
 return m.vocab(m.body[2](y+layer.ff(y)))
def basis(diff):
 u=diff/diff.norm()
 rs=t.tensor(np.random.default_rng(188).standard_normal((4,96)),device=u.device,dtype=u.dtype)
 vec=[u]
 for r in rs:
  for v in vec:r=r-v*r.dot(v)
  vec.append(r/r.norm())
 a=t.stack(vec);t.testing.assert_close(a@a.T,t.eye(5,device=a.device,dtype=a.dtype),atol=2e-6,rtol=0)
 return a
@t.no_grad()
def fixture(dev):
 for arm in ['dot','radial']:
  m=make(arm,8711,dev)
  x=t.arange(32,device=dev).reshape(2,2,8)
  h=hidden(m,x).flatten(0,1)
  mask=t.ones_like(h[:,:,0],dtype=t.bool)
  y=predict(m,h,h,h,mask,arm)
  t.testing.assert_close(y,m(x[:,:,:-1].flatten(0,1))[0].flatten(0,1),rtol=1e-4,atol=1e-5)
  z=h.clone();z[:,3,:]+=t.arange(96,device=dev)
  w=predict(m,h,z,h,mask,arm).reshape(4,7,-1)
  t.testing.assert_close(w[:,[0,1,2,4,5,6]],y.reshape(4,7,-1)[:,[0,1,2,4,5,6]])
  assert (w[:,3]-y.reshape(4,7,-1)[:,3]).abs().max()>.001
  basis(h[0,0].double())
 print('fixture passed',dev,flush=True)
@t.no_grad()
def study(m,arm,frames,out):
 x,mask=frames[0];mask=mask & (x[0,:,1:]==x[1,:,1:]);s=[]
 for i in range(0,len(mask),32):
  h=hidden(m,x[:,i:i+32])
  s.append(h[:,mask[i:i+32]].double().sum(1))
 mu=t.stack(s).sum(0)/mask.sum()
 vec=basis(mu[0]-mu[1]).float();u=vec[0];mid=mu.mean(0).float()@u
 out[arm+'vec']=vec.cpu().numpy()
 for n,(x,mask) in zip(panels[1:],frames[1:]):
  rows=[];err=[]
  for i in range(0,len(mask),32):
   ids=x[:,i:i+32];ok=mask[i:i+32]
   h=hidden(m,ids);a=h.flatten(0,1);ix=ok.repeat(2,1)
   label=ids[:,:,1:].flatten(0,1)[ix]
   same=label.chunk(2)[0]==label.chunk(2)[1]
   pos=h@u
   gap=(pos.flip(0)-pos).flatten(0,1).unsqueeze(-1)
   patch=a+gap*u
   def pool(v):
    z=t.zeros_like(ok,dtype=t.double);z[ok]=v.double();return z.sum(1)
   native=predict(m,a,a,a,ix,arm).double().log_softmax(1)
   base=-native.gather(1,label[:,None]).squeeze(1)
   def stat(q,r):
    alt=predict(m,a,q,r,ix,arm).double().log_softmax(1)
    delta=-alt.gather(1,label[:,None]).squeeze(1)-base
    kl=(native.exp()*(native-alt)).sum(1)
    return [*delta.chunk(2),kl.reshape(2,-1).mean(0)]
   d=gap*u
   fixed=((mu[0]-mu[1]).norm().float()*t.tensor([-1.,1.],device=a.device)[:,None].expand(-1,len(ok)).reshape(-1,1,1))*u
   cols=[t.ones_like(same)]
   for q,r in [(a+d,a),(a,a+d),(a+d,a+d),(a+d/2,a),(a-d,a),(a+fixed,a)]:
    cols.extend(stat(q,r))
   rows.append(t.stack([t.stack([pool(x*flag) for x in cols],1) for flag in (same,~same)],1))
  mat=t.cat(rows);assert t.isfinite(mat).all()
  out[arm+n]=mat.cpu().numpy()
  print(arm,n,'checked',flush=True)
def runlayer(k,seed):
 fixture('cuda')
 frames=[frame(n,'cuda') for n in panels]
 ref=Path('../xbyte-mixed-v1/slurm-55374562_'+str(seed-8711+3)+'.out').read_text().splitlines()
 perm=np.random.default_rng(seed).permutation(16384)
 a=np.load('../xbyte-neural-v1/Sfit.npz')['x'].copy()
 b=np.load('../xbyte-shift-v1/Mfit.npz')['x']
 idx=np.random.default_rng(71429+int(k)).permutation(16384)[:8192]
 a[idx]=b[idx]
 x=t.tensor(a[perm],device='cuda',dtype=t.long)
 out={}
 prev=np.load('../xbyte-policy-v1/'+k+str(seed)+'.npz')
 for arm in ['dot','radial']:
  m=make(arm,seed,'cuda')
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(513):
   if j in [0,128,512]:
    h=digest(m.parameters())
    if k=='0' or j==0:assert f'2 {seed} {arm} {j} {h}' in ref
    if j==512:
     study(m,arm,frames,out)
     np.testing.assert_array_equal(out[arm+'vec'],prev[arm+'vec'])
    assert h==digest(m.parameters())
    print(k,seed,arm,j,h,flush=True)
   if j==512:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   opt.param_groups[0]['lr']=lr
   a=x[j*32:j*32+32]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()

 np.savez_compressed('prefix'+k+str(seed)+'.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 if len(sys.argv)==1:fixture('cpu')
 else:runlayer(sys.argv[1],int(sys.argv[2]))
