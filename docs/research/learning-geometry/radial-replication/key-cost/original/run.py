from base import *
from transfer import masks
from pathlib import Path
t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
def fit(keys):
 K=t.cat(keys).transpose(0,1).reshape(3,-1,64).double().numpy()
 rows=[];S=[]
 for k in K:
  X=np.column_stack((np.ones(len(k)),k))
  c=(k*k).sum(1)*.5
  w,_,rank,s=np.linalg.lstsq(X,c,rcond=None)
  assert rank==65
  assert np.max(abs(X.T@(c-X@w))/len(k))<1e-8
  rows.append(w);S.append(s)
 return t.tensor(np.stack(rows),device=keys[0].device),np.array(S)
def attn(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm);mask=self.future[:l,:l]
 def soft(a):return a.masked_fill(mask,-t.inf).softmax(-1)
 if self.mode=='fit':
  self.keys.append(k.cpu());a=soft(z)
 else:
  Q,K=q.double(),k.double()
  A=self.coef[:,0][None,:,None];B=self.coef[:,1:][None,:,None,:]
  c=.5*K.square().sum(-1);r=c-A-(K*B).sum(-1)
  radial=self.arm=='radial'
  if self.check:
   shift=t.linspace(-.25,.25,64,device=k.device,dtype=t.double)
   X=K+shift;Y=Q+shift
   a2=A-(B*shift).sum(-1)-shift.square().sum()/2
   r2=X.square().sum(-1)*.5-a2-(X*(B+shift)).sum(-1)
   t.testing.assert_close(r2,r,atol=1e-10,rtol=0)
   raw=Q@K.transpose(-1,-2)-c.unsqueeze(-2)
   split=(Q-B)@K.transpose(-1,-2)-r.unsqueeze(-2)-A[...,None]
   trans=Y@X.transpose(-1,-2)-X.square().sum(-1).unsqueeze(-2)*.5
   t.testing.assert_close(raw,split,atol=1e-10,rtol=0)
   for sham in (trans,raw+2.):
    t.testing.assert_close(soft(raw/8),soft(sham/8),atol=1e-10,rtol=0)
  delta=(1 if radial else -1)*r.unsqueeze(-2)/8
  if self.mode=='rot':
   j=t.arange(l,device=x.device)
   perm=(j[None,:]-1)%(j[:,None]+1)
   delta=delta.expand(-1,-1,l,-1).gather(3,perm[None,None].expand(b,3,l,l))
   if self.check:
    t.testing.assert_close(delta.masked_fill(mask,0).sort(-1).values,((1 if radial else -1)*r.unsqueeze(-2)/8).expand_as(delta).masked_fill(mask,0).sort(-1).values,rtol=0,atol=0)
  if self.mode=='native':delta=t.zeros_like(delta)
  edit=z+delta.float()
  a=soft(edit)
  u=z.double().masked_fill(mask,-t.inf);w=edit.double().masked_fill(mask,-t.inf)
  kl=w.logsumexp(-1)-u.logsumexp(-1)-(u.softmax(-1)*(edit.double()-z.double())).sum(-1)
  assert kl.min()>-1e-9
  self.stats=t.stack([kl.mean(-1),r.mean(-1),r.square().mean(-1),c.square().mean(-1)],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def forward(m,u,a):
 return last(m,first(m,u[:,:-1],a,None)+a[...,None]*m.flag)
@t.no_grad()
def main(seed,arch):
 name=f'{arch}-{seed}-C.npz'
 src=Path('../xpieceprefixtrust-v1')
 m=make(192,arch,seed,'cuda');m.flag=t.nn.Parameter(t.zeros(192,device='cuda'))
 m.load_state_dict(t.load(src/(name+'.pt'),weights_only=True))
 with np.load(src/name) as d:
  assert digest(m.parameters())==d['trace'][-1]
  bag={'trace':d['trace']};beta=float(d['scale2048']);bag['beta']=beta
 def readids(n):return t.tensor(np.load(n+'.npy'),device='cuda',dtype=t.long)
 dev=readids('dev');sp=readids('dev-span')>1
 assert len(dev)==1024
 blocks=list(m.body[:2])
 original=forward(m,dev[:32],sp[:32])
 for h in blocks:h.mode='fit';h.keys=[];h.forward=attn.__get__(h,Block)
 for u,a in zip(dev.split(32),sp.split(32)):forward(m,u,a)
 for i,h in enumerate(blocks):
  h.coef,bag['sv'+str(i)]=fit(h.keys);h.coef=h.coef.to(m.flag.device);h.keys.clear()
  bag['coef'+str(i)]=h.coef.cpu().numpy();h.mode='native';h.check=True
 assert t.equal(original,forward(m,dev[:32],sp[:32]))
 with np.load('views.npz') as f:flags=t.tensor(f['table'],device='cuda')
 for panel in ['wire','reviews','xsum','arxiv','c4','denver','king','alameda','openstax']:
  x=readids(panel)
  if panel in ['wire','reviews','xsum','arxiv','c4']:x=x[:256]
  ids=t.arange(2046,device='cuda');rows=[];stats=[]
  for batch,u in enumerate(x.split(32)):
   a=masks(u[:,:-1],flags);y=u[:,1:]
   series=[];aux=[]
   for kind,modes in enumerate([('native','native'),('edit','edit'),('rot','rot'),('edit','native'),('native','edit'),('native','native')]):
    for h,mode in zip(blocks,modes):h.mode=mode;h.check=batch==0
    logits=forward(m,u,a)
    if kind==0:base=logits
    if kind==5:
     assert t.equal(base,logits);continue
    aux.append(t.stack([h.stats for h in blocks],1))
    if batch==0:
     alt=u.clone();alt[:,75:]=0
     assert t.equal(logits[:,:75],forward(m,alt,masks(alt[:,:-1],flags))[:,:75])
    z=logits.double();truth=z.gather(-1,y[...,None])
    r=1+((z>truth)|((z==truth)&(ids<y[...,None]))).sum(-1)
    nll=(z*beta).logsumexp(-1)-truth.squeeze(-1)*beta
    series.append(t.stack([nll,r.double().log(),(r==1).double()],2).mean(1))
   rows.append(t.stack(series,1));stats.append(t.stack(aux,1))
  bag[panel]=t.cat(rows).cpu().numpy()
  bag[panel+'_stats']=t.cat(stats).cpu().numpy()
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
