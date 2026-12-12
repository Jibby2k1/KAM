from train import *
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
 old=data('old')
 key=f'pair{cell}_{seed}'
 with open('expected.json') as f:expected=json.load(f)[key]
 models=[]
 arm=['dot','radial'][cell//2]
 bag={}
 for i,mode in enumerate((0,3,5,5)):
  trace=[];mask=rule(l,i)
  m=make(192,arm,seed,'cuda')
  base=list(m.parameters())
  opt=t.optim.AdamW([dict(params=base),dict(params=[],weight_decay=0.)],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  losses=[];grads=[]
  for j in range(1025):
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
  models.append(m.eval().requires_grad_(False))
  print(key,i,'replayed',flush=True)
 for k,name in enumerate(('xsum','arxiv')):
  w,u=data(name)
  for i in range(2):
   bag[f'base{i}_{k}']=evaluate(models[i],(w,u),(0,3)[i])
  for i in (2,3):
   values=[];errors=[]
   for a,b in zip(w.split(64),u.split(64)):
    v,e=score_patch(models[i],a,b)
    values.append(v.cpu().numpy());errors.append(e.cpu().numpy())
   bag[f'cells{i}_{k}']=np.concatenate(values,axis=2)
   bag[f'error{i}_{k}']=np.stack(errors)
 np.savez_compressed(key+'.npz',**bag)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
