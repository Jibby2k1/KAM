from component import *
meta=np.load('inputs.npz')
def f32(z):return t.as_tensor(z,dtype=t.float32,device=dev)
@t.no_grad()
def stats(z,y,h,H,alpha,r,ordinary,check=False):
 # Return loss, byte loss, top-1 and reciprocal rank.
 p=z.softmax(-1)
 mass=p@H
 idx=t.arange(len(y),device=z.device)
 c=h[y];p0=p[idx,y];m0=mass[idx,c]
 def row(q,pm,cm):
  rank=(q>pm[:,None]).sum(1)+1
  return t.stack([-pm.log(),-cm.log(),(q.argmax(-1)==y).float(),1/rank],1)
 out=[row(p,p0,m0)]
 if ordinary:
  for weight,prior in ((1/41,r),(alpha[:,None],r),(alpha[:,None],r.roll(73))):
   mix=mass+weight*(prior-mass)
   new=p*(mix/mass)[:,h]
   val=new[idx,y]
   out.append(row(new,val,mix[idx,c]))
   if check:
    t.testing.assert_close(new.sum(1),t.ones_like(p0),atol=3e-5,rtol=0)
    t.testing.assert_close(new@H,mix,atol=3e-5,rtol=0)
    t.testing.assert_close(val.log()-p0.log(),mix[idx,c].log()-m0.log(),atol=6e-6,rtol=0)
    t.testing.assert_close(new[:16]/mix[:16,h],p[:16]/mass[:16,h],atol=2e-6,rtol=0)
 return t.stack(out,1)
@t.no_grad()
def calibrated(m,a):
 # map calibration and comparison groups independently
 def logits(u):return m(u[:,:-1].clamp_min(0))[0]
 z=t.cat([logits(b) for b in a[:768].split(64)])
 y=a[:768,1:]
 mask=y>=0
 target=z.gather(2,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
 beta=t.tensor(1.,device=a.device)
 for _ in range(5):
  p=(z*beta).softmax(-1)
  mu=(p*z).sum(-1)
  var=(p*z.square()).sum(-1)-mu.square()
  beta=(beta-((mu-target)*mask).sum()/(var*mask).sum()).clamp(.6,1.4)
 del z,p
 return beta.item()
@t.no_grad()
def evaluate(m,frame,n,k,h,H,r,ordinary,step,beta):
 compact=np.load('../xbyte-spacing-v1/'+n+'-edit.npz')
 alpha=f32(meta['alpha']); frequent=tensor(meta['frequent']).bool()
 match=f32(meta[n+str(k)])
 punct=tensor([i in list(range(33,48))+list(range(58,65))+list(range(91,97))+list(range(123,127)) for i in range(256)]).bool()
 endspace=tensor([w[-1]==chr(288) for w,i in sorted(json.load(open('../xbyte-neural-v1/stream.json'))['model']['vocab'].items(),key=lambda kv:kv[1]) if i>=2]).bool()
 pools=[]
 for edited in range(2):
  if edited:
   a=tensor(compact['x'][1,k]);start=tensor(compact['start'][1])
  else:a=frame[768:];start=t.ones(len(a),device=dev,dtype=t.long)
  groups=[]
  for i,b in enumerate(a.split(32)):
   ix=slice(i*32,(i+1)*32)
   valid=(b[:,1:]>=0)&(t.arange(1,b.size(1),device=dev)>=start[ix,None])
   prev=b[:,:-1].clamp_min(0);yy=b[:,1:].clamp_min(0)
   z=m(prev)[0].flatten(0,1)
   fmt=endspace[prev]&punct[h[yy]]
   pieces=frequent[yy]
   weights=t.stack([valid,pieces,fmt,~(pieces|fmt),valid if edited else match[ix]],2).float()*valid[:,:,None]
   values=[]
   for scale in [1.,beta]:
    scores=stats(z*scale,yy.flatten(),h,H,alpha[prev.flatten()],r,ordinary,i==0)
    values.append(scores.reshape(len(b),b.size(1)-1,-1))
   agg=weights.transpose(1,2).double() @ t.cat([t.ones_like(weights[:,:,:1]),*values],2).double()
   groups.append(agg.reshape(8,4,5,-1).sum(1))
  pools.append(t.cat(groups).cpu().numpy())
 return np.stack(pools)
