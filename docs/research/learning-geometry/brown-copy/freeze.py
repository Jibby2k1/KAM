from pointer import *
from visible import tape
base='../xbyte-pointer-v1/'
def replay(k,seed,q,arm,fit,head):
 x,v=fit
 net=make(q,seed,'cuda')
 layer=t.nn.Linear(96,1,device='cuda')
 t.nn.init.zeros_(layer.weight);t.nn.init.constant_(layer.bias,math.log(3/7))
 params=list(net.parameters())+(list(layer.parameters()) if arm=='learn' else [])
 opt=t.optim.AdamW(params,lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 for j in range(512):
  opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  a=x[32*j:32*j+32];z=v[32*j:32*j+32];y=a[:,1:]
  logits,h=net(a[:,:-1].clamp_min(0))
  loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1)
  if arm=='learn':
   active=z[:,:,0].bool()
   g=gate(arm,h[active],layer)
   p=ratio(logits[active],y[active],head)
   d=saving(p,z[:,:,1][active],g)
   loss=loss-d.sum()/(y>=0).sum()
  opt.zero_grad(set_to_none=True);loss.backward()
  t.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 assert digest(params)==json.load(open(base+'res'+k+str(seed)+'.json'))['hashes'][q+arm]
 return net,layer
def expand(a,confidence):
 values=F.one_hot(a[:,3:8].long(),16).flatten(1).double()
 return t.cat([values,a[:,8:22],confidence[:,None],confidence.exp()[:,None]],1)
def permute(rows):
 r=rows.cpu().numpy().astype(int)
 c=np.bincount(r); off=np.cumsum(c)-c;idx=np.arange(len(r))
 ix=off[r]+(idx-off[r]+c[r]//2)%c[r]
 assert np.array_equal(r[ix],r)
 return t.tensor(ix,device=rows.device)
@t.no_grad()
def extract(k,n,model,head):
 f=tape(k,n);x=t.tensor(f['x'],device=head.device,dtype=t.long)
 a=t.tensor(np.load(k+n+'features.npz')['a'],device=head.device)
 feats=[]; costs=[]
 for i in range(0,len(x),32):
  row=x[i:i+32];y=row[:,1:]
  logits,h=model[0](row[:,:-1].clamp_min(0))
  z=a[(a[:,0]>=i)&(a[:,0]<i+32)]
  r=z[:,0].long()-i;j=z[:,1].long()
  ls=logits[r,j].double()
  p=ratio(ls,y[r,j],head)
  conf=ls.masked_fill(~(head[None,:]==z[:,22,None]),-t.inf).logsumexp(1)-ls.logsumexp(1)
  feats.append((p,h[r,j].double(),expand(z,conf),model[1](h[r,j]).squeeze(1).double()))
  valid=t.arange(1,row.size(1),device=x.device)>=t.tensor(f['start'][i:i+32],device=x.device)[:,None]
  costs.append((valid*F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none',ignore_index=-1).reshape_as(y).double()).sum(1))
 p,h,feat,g=[t.cat(col) for col in zip(*feats)]
 assert feat.shape==h.shape and h.size(1)==96
 return dict(state=h,explicit=feat,scalar=h[:,:1]*0,union=t.cat([feat,h],1),sham=t.cat([feat,h[permute(a[:,0])]],1)),p,a[:,2],g,t.cat(costs),a[:,0].long()
def fitgate(x,p,v):
 avg=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6)
 z=(x-avg)/sd
 w=t.zeros(x.size(1),device=x.device,dtype=x.dtype,requires_grad=True)
 b=t.tensor(math.log(3/7),device=x.device,dtype=x.dtype,requires_grad=True)
 opt=t.optim.Adam([w,b],lr=.03,foreach=False)
 for _ in range(256):
  loss=-saving(p,v,z@w+b).mean()+.001*w.square().sum()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 return (w.detach()/sd,(b.detach()-avg@(w.detach()/sd)))
def run(k,seed):
 test('cuda')
 head=t.tensor(first(k),device='cuda')
 order=np.random.default_rng(seed).permutation(16384)
 x=t.tensor(tape(k,'fit')['x'][order],device='cuda',dtype=t.long)
 v=t.tensor(np.load(base+k+'fitvote.npz')['v'][order],device='cuda')
 fits={};models={};out={}
 for q in ('dot','radial'):
  models[q]=replay(k,seed,q,'raw',(x,v),head)
  models[q+'joint']=replay(k,seed,q,'learn',(x,v),head)
  c=[extract(k,n,models[q],head) for n in ['fineweb','c4']]
  p,vote=[t.cat([z[i] for z in c]) for i in [1,2]]
  for arm in c[0][0]:
   fits[q+arm]=fitgate(t.cat([z[0][arm] for z in c]),p,vote)
   out[q+arm+'weights']=t.cat([fits[q+arm][0],fits[q+arm][1][None]]).cpu().numpy()
  print('fixed',q,flush=True)
 label=k+str(seed)
 np.savez('weights'+label+'.npz',**out)
 for q,net in models.items():
  feats,p,vote,g,cost,rows=extract(k,'brown',net,head)
  def score(gate):
   return cost.cpu().numpy()-np.bincount(rows.cpu().numpy(),saving(p,vote,gate).cpu().numpy(),minlength=len(cost))
  if q.endswith('joint'):
   out[q]=score(g);continue
  out[q+'raw']=cost.cpu().numpy()
  for arm,z in feats.items():
   w,b=fits[q+arm];out[q+arm]=score(z@w+b)
 assert all(np.isfinite(d).all() for d in out.values())
 np.savez('transfer'+label+'.npz',**out)
 print('done',label,flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 run(sys.argv[1],int(sys.argv[2]))
