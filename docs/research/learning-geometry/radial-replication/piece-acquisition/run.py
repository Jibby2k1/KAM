from train import *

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

def slices(m,a):
 views=[]
 for b in m.body[:2]:
  if a=='A':views.extend([b.qkv.weight,b.out.weight])
  if a.startswith('M'):
   k=int(a[-1])
   views.extend([b.ff[1].weight[k::2],b.ff[3].weight[:,k::2]])
 assert sum(v.numel() for v in views)==(0 if a=='F' else 294912)
 return [(v,v.detach().clone()) for v in views]

@t.no_grad()
def restore(pairs):
 for v,snap in pairs:v.copy_(snap)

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
 for a in ['F','A','M0','M1']:
  for i,mode in [(2,5),(3,5)]:

   trace=[];mask=rule(l,i)
   m=make(192,arm,seed,'cuda')
   fixed=slices(m,a)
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
    losses.append(loss.detach());opt.step();restore(fixed)
   trace.extend([signature(t.stack(v).cpu().numpy()) for v in (losses,grads)])
   trace.append(signature(evaluate(m,(old[0],rule(old[1],i)),mode)))
   assert all(t.equal(v,y) for v,y in fixed)
   assert trace[0]==expected[i][0]
   if a=="F":assert trace==expected[i],(key,i,[j for j,(a,b) in enumerate(zip(trace,expected[i])) if a!=b])

   bag[f'hash{a}{i}']=np.array(trace)
   for k,name in enumerate(('xsum','arxiv')):
    w,u=[v[:512] for v in data(name)]
    groups=[]
    for xx,ll in zip(w.split(64),u.split(64)):
     vals,errs=score_patch(m,xx,ll)
     groups.append(vals.double().reshape(2,2,8,-1,2).sum(3).cpu().numpy())
    scores=np.concatenate(groups,axis=2)
    if a=='F':
     with np.load('../xpiecelearn-v1/'+key+'.npz') as prior:
      ref=prior[f'e6_{k}'][i-2,i-2].sum(-1)
      np.testing.assert_array_equal(scores[...,0],ref)
    bag[f's{a}{i}{k}']=scores
   print(key,a,i,'checked',flush=True)
 np.savez_compressed(key+'.npz',**bag)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
