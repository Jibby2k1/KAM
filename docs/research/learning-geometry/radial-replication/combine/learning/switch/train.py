import numpy as np,torch as t,sys,math
from decoder import Decoder,Block,digest
def radial(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 norm=k.square().sum(-1)
 if getattr(self,"rotate",False):norm=norm.roll(1,1)
 s=(q@k.transpose(-1,-2)-.5*norm.unsqueeze(2))/math.sqrt(d//3)
 a=s.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def run(seed,cell,device='cuda',steps=1024):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 data={k:t.tensor(a,dtype=t.long,device=device) for k,a in np.load('tokens.npz').items()}
 rng=np.random.default_rng(seed+9900)
 blocks=np.stack([rng.permutation(4096) for _ in range(4)])
 grouped=(4*blocks[:,:,None]+np.arange(4)).reshape(4,16384)
 shuffled=np.stack([rng.permutation(epoch) for epoch in grouped])
 idx=np.stack([grouped,grouped]).reshape(2,1024,64)
 assert np.all(np.sort(idx.reshape(8,-1),axis=1)==np.arange(16384))
 assert (np.diff(idx[1].reshape(-1,4),axis=1)==1).all()
 results={"idx":idx}
 for arm in [3]:
  condition=arm%2
  ix=t.tensor(idx[condition],device=device)
  t.manual_seed(seed)
  m=Decoder(d=96,V=21).to(device)
  if cell:
   for h in m.body[:2]:h.forward=radial.__get__(h,Block)
  opt=t.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False)
  def logit(x):
   e=m.embed(x)
   if arm>=2:
    names=t.stack([e[:,i:i+5] for i in (0,8,16,24,33)],1)
    pooled=sum(t.roll(names[:,:,k],19*k,-1) for k in range(5))/math.sqrt(5)
    e=e.clone()
    for k,i in enumerate((4,12,20,28,37)):e[:,i]=pooled[:,k]
   h=m.body(e+m.pos[:x.size(1)])
   l=m.vocab(h[:,-1])
   return l[:,18]-l[:,17]
  out=[];loss=[]
  for j in range(steps+1):
   if j in (0,64,128,256,512,1024,steps):
    print(arm,j,digest(m.parameters()),flush=True)
    with t.no_grad():
     x=t.cat([data['held'],data['x'][condition]])
     if device=="cpu":x=x[:64]
     out.append(t.cat([logit(a) for a in x.split(512)]).cpu().numpy())
   if j==steps:break
   z=logit(data['x'][condition,ix[j]])
   l=t.nn.functional.softplus(-z*data['y'][ix[j]]).mean()
   opt.zero_grad(set_to_none=True);l.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step();loss.append(l.detach())
  results[str(arm)]=np.stack(out)
  with t.no_grad():
   changed=[]
   for mode in ("10","01","11","rr","r0","0r"):
    for layer,bit in zip(m.body[:2],mode):
     layer.rotate=bit=='r'
     active=bit=="r" or (bool(cell) != (bit=="1"))
     layer.forward=(radial if active else Block.forward).__get__(layer,Block)
    x=data["held"][16384:]
    if device=="cpu":x=x[:64]
    changed.append(t.cat([logit(a) for a in x.split(512)]).cpu().numpy())
   results["edits"]=np.stack(changed)
  results['loss'+str(arm)]=t.stack(loss).cpu().numpy()
 assert np.array_equal(idx[0],idx[1])
 assert all(np.isfinite(x).all() for x in results.values())
 if device=='cuda':np.savez_compressed(f'pair{cell}_{seed}.npz',**results)
if __name__=='__main__':
 if len(sys.argv)==1:
  for c in (0,2):run(1610,c,'cpu',2)
 else:run(int(sys.argv[1]),int(sys.argv[2]))
