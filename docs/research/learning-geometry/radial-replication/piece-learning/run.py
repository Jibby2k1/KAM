from train import *
from swap import crossed,geometry
from copy import deepcopy
steps=[0,32,128,256,512,768,1024]
from score_patch import score_patch
import json,hashlib
def signature(v):
 return hashlib.sha256(v.tobytes()).hexdigest()
def rule(l,i):
 if i!=3:return l
 y=t.zeros_like(l)
 y[:,1:]=l[:,:-1]
 return y
def main(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 cv=lambda a:t.tensor(a,device='cuda',dtype=t.long)
 def data(name):
  a=cv(np.load(name+'.npy'));u=cv(np.load(name+'-span.npy'))
  return a[-len(u):],u
 order=cv(np.random.default_rng(93831).permutation(32768))
 x,l=[t.cat(v)[order] for v in zip(data('newsfit'),data('medfit'))]
 old=data('xsum')
 key=f'pair{cell}_{seed}'
 with open('expected.json') as f:expected=json.load(f)[key]
 models=[]
 arm=['dot','radial'][cell//2]
 bag={}
 for i,mode in [(2,5),(3,5)]:
  states=[]
  trace=[];mask=rule(l,i)
  m=make(192,arm,seed,'cuda')
  base=list(m.parameters())
  opt=t.optim.AdamW([dict(params=base),dict(params=[],weight_decay=0.)],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  losses=[];grads=[]
  for j in range(1025):
   if j in steps:states.append(deepcopy(m.state_dict()))
   if j in checks:trace.append(digest(m.parameters()))
   if j==1024:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
   for group in opt.param_groups:group['lr']=lr
   w=x[32*j:32*(j+1)]
   z=pooled(m,w[:,:-1],mask[32*j:32*(j+1)],mode)
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
  trace.extend([signature(t.stack(v).cpu().numpy()) for v in (losses,grads)])
  trace.append(signature(evaluate(m,(old[0],rule(old[1],i)),mode)))
  assert trace==expected[i],(key,i,[j for j,(a,b) in enumerate(zip(trace,expected[i])) if a!=b])
  bag[f'hash{i}']=np.array(trace)
  models.append(states)
  print(key,i,'replayed',flush=True)
 ids=t.tensor(np.argsort(-np.bincount(x.cpu().numpy().ravel(),minlength=2046),kind='stable')[:256],device=x.device)
 pair=[make(192,arm,seed,'cuda').eval().requires_grad_(False) for _ in range(2)]
 panels=[tuple(z[:512] for z in data(name)) for name in ('xsum','arxiv')]
 for j,step in enumerate(steps):
  for m,states in zip(pair,models):m.load_state_dict(states[j])
  if not j:assert digest(pair[0].parameters())==digest(pair[1].parameters())
  before=[digest(m.parameters()) for m in pair]
  geom=t.stack([geometry(m,ids) for m in pair])
  if not j:initial=geom[0].clone()
  changes=t.stack([geom[0]-initial,geom[1]-initial,geom[0]-geom[1]])
  bag[f'geo{j}']=changes.square().mean((-1,-2)).sqrt().cpu().numpy()
  for k,(w,u) in enumerate(panels):
   totals=[]
   for a,b in zip(w.split(64),u.split(64)):
    values=crossed(pair,a,b).double()
    if not j:assert t.equal(values,values[0,0].expand_as(values))
    for i in range(2):
     native=evaluate(pair[i],(a,rule(b,i+2)),5)
     np.testing.assert_array_equal(native[...,0],values[i,i,i,i].cpu().numpy())
    event=(b>0).long()*2+(rule(b,3)>0).long()
    group=t.stack([(values*(event==g)).reshape(2,2,2,2,8,-1).sum(-1) for g in range(4)],-1)
    t.testing.assert_close(group.sum((-1,-2)),values.sum((-1,-2)))
    totals.append(group.cpu().numpy())
   bag[f'e{j}_{k}']=np.concatenate(totals,axis=-2)
  assert before==[digest(m.parameters()) for m in pair]
  print(key,step,'checked',flush=True)
 np.savez_compressed(key+'.npz',**bag)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
