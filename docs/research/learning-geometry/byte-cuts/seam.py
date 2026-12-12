from pool import *
def projections(device):
 v=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 seq=[bytes(ord(c)-256 for c in s) for s,i in sorted(v.items(),key=lambda h:h[1]) if i>=2]
 H=F.one_hot(t.tensor([s[0] for s in seq],device=device),256).double()
 frames=[]
 for n in panels[1:]:
  a,b=[np.load(p+n+'.npz') for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
  u=a['start'];assert np.array_equal(u,b['start'])
  x=np.stack([a['x'],b['x']])
  for j,i in enumerate(u):
   assert b''.join(seq[k] for k in x[0,j,:i])==b''.join(seq[k] for k in x[1,j,:i])
   assert seq[x[0,j,i]][0]==seq[x[1,j,i]][0]
  label=t.tensor(x[:,np.arange(len(u)),u],device=device,dtype=t.long)
  pref=np.where(np.arange(u.max())<u[:,None],x[:,:,:u.max()],0)
  g=np.load(n+'.npz')
  frames.append((t.tensor(pref,device=device,dtype=t.long),t.tensor(u,device=device),H.argmax(1)[label[0]],g['cut']))
  frames.append((t.tensor(g['x'],device=device,dtype=t.long),t.tensor(g['u'],device=device),t.tensor(g['y'],device=device),g['cut']))
 return H,frames
@t.no_grad()
def predict_all(net,x,u):
 return t.cat([net(a)[0][t.arange(len(a),device=a.device),s-1].double().log_softmax(-1) for a,s in zip(x.split(64),u.split(64))])
def geo(a,b):return ((a.log()+b.log())/2).softmax(-1)
@t.no_grad()
def evaluate_all(nets,H,frames):
 out=[]
 for x,u,y,end in frames:
  A,B=[predict_all(nets[0],z,u) for z in x]
  P,Q=A.exp()@H,B.exp()@H
  U,V=[predict_all(net,z,u).exp()@H for net,z in zip(nets[1:],x)]
  ps=t.stack([P,Q,geo(P,Q),(P+Q)/2,((A+B)/2).softmax(-1)@H,U,V,geo(U,V),(U+V)/2])
  t.testing.assert_close(ps.sum(2),t.ones_like(ps[:,:,0]),atol=1e-10,rtol=0)
  loss=-ps[:,t.arange(len(y),device=y.device),y].log()
  idx=t.tensor(end,device=y.device)
  band=((idx-64)//16).clamp(max=3)
  flag=t.stack([t.ones_like(y)]+[band==i for i in range(4)])
  vals=t.cat([loss,(ps.argmax(2)==y).double(),t.ones_like(loss[:1])])
  out.append((vals[:,None,:]*flag[None,:,:]).reshape(19,5,768,4).sum(3).cpu().numpy())
 return np.stack(out)
def run(seed):
 H,frames=projections('cuda')
 perm=np.random.default_rng(8711).permutation(16384)
 a=np.load('../xbyte-neural-v1/Sfit.npz')['x']
 b=np.load('../xbyte-shift-v1/Mfit.npz')['x']
 assert np.array_equal(a<0,b<0)
 idx=np.random.default_rng(71429).permutation(16384)[:8192]
 mixed=a.copy();mixed[idx]=b[idx]
 out={}
 for arm in ['dot','radial']:
  nets=[]
  for i,T in enumerate([mixed,a,b]):
   x=t.tensor(T[perm],device='cuda',dtype=t.long)
   m=make(arm,seed,'cuda')
   opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
   for j in range(513):
    if j in [0,128,512]:print(i,seed,arm,j,digest(m.parameters()),flush=True)
    if j==512:break
    opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
    batch=x[j*32:j*32+32]
    y=m(batch[:,:-1].clamp_min(0))[0]
    loss=F.cross_entropy(y.flatten(0,1),batch[:,1:].flatten(),ignore_index=-1)
    opt.zero_grad(set_to_none=True);loss.backward()
    t.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
   nets.append(m)
  out[arm]=evaluate_all(nets,H,frames)
 np.savez_compressed(f'cut{seed}.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 run(int(sys.argv[1]))
