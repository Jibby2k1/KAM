from train import *
dev='cuda'
def tensor(x):return t.as_tensor(x,device=dev,dtype=t.long)
def data(name):
 d=np.load(name+'.npz')
 a,b=[np.load(p+name+'.npz')['x'] for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
 assert np.array_equal(a<0,b<0)
 return [tensor(x) for x in [np.stack([a,b]),d['x'],d['u'],d['label'],d['y']]]
def aux(z,h,lab,y):
 log=z.log_softmax(-1)
 def byte(target):return -log.masked_fill(h[None]!=target[:,None],-t.inf).logsumexp(-1)
 return t.stack([byte(y)*0,byte(y.roll(1)),F.cross_entropy(z,lab,reduction='none'),byte(y)]).mean(1)
@t.no_grad()
def score(m,frame,H):
 a,x,u,lab,y=frame
 stats=[]
 for i in range(0,len(y),64):
  s=slice(i,i+64)
  r=t.arange(len(y[s]),device=dev)
  ps=[];extra=[]
  for k in range(2):
   z=m(x[k,s])[0][r,u[s]-1].double()
   p=z.softmax(-1)@H
   ps.append(p)
   token=F.cross_entropy(z,lab[k,s],reduction='none')
   v=a[k,s]
   pred=m(v[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(pred.flatten(0,1),v[:,1:].flatten(),ignore_index=-1,reduction='none').reshape(len(r),-1)
   extra.extend([token,loss.double().sum(1),(v[:,1:]>=0).sum(1)])
  mtx=[]
  for p in ps+[sum(ps)/2]:
   conf,win=p.max(-1)
   mtx.extend([-p[r,y[s]].log(),(win==y[s]).double(),conf])
  stats.append(t.stack(mtx+extra,-1))
 return t.cat(stats).cpu().numpy()
def main(seed,arm):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 v=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 h=tensor([ord(w[0])-256 for w,i in sorted(v.items(),key=lambda z:z[1]) if i>=2])
 H=F.one_hot(h,256).double()
 a,x,u,lab,y=data('fit')
 assert t.equal(h[lab],y.expand_as(lab))
 frames=[data(n) for n in panels]
 perm=tensor(np.random.default_rng(8711).permutation(16384))
 ix=t.zeros_like(perm);ix[tensor(np.random.default_rng(71429).permutation(16384)[:8192])]=1
 result={}
 for mode in range(4):
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(513):
   if j in [0,128,512]:
    print(mode,j,digest(m.parameters()),flush=True)
    if j or not mode:result[f'm{mode}j{j}']=np.stack([score(m,f,H) for f in frames])
   if j==512:break
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   b=perm[j*32:j*32+32];k=ix[b];w=a[k,b]
   z=m(w[:,:-1].clamp_min(0))[0]
   native=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),ignore_index=-1)
   q=m(x[k,b])[0][t.arange(32,device=dev),u[b]-1]
   loss=native+.025*aux(q,h,lab[k,b],y[b])[mode]
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
 assert all(np.isfinite(z).all() for z in result.values())
 np.savez_compressed(f'{arm}{seed}.npz',**result)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
