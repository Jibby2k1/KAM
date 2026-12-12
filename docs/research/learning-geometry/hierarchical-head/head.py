from study import *
spec=['frozen','exposure','intercept','group','group+hist','random','random+hist','token','token+hist']
def features(state,projection):
 return t.cat([state,t.ones_like(state[...,:1]),((state@projection)**2-1)/math.sqrt(2)],-1)
class Offset(t.nn.Module):
 def __init__(self,i,h,sham,init):
  super().__init__()
  self.i=i
  self.groups=h if i<5 else sham if i<7 else None
  if i==2:self.offset=t.nn.Parameter(init.new_zeros(256))
  else:
   k=12 if i<7 else 2
   self.left=t.nn.Parameter(init[:,:k].clone())
   self.right=t.nn.Parameter(init.new_zeros(k,256 if i<7 else 2046))
 def forward(self,x):
  if self.i==2:return self.offset[self.groups]
  z=x@self.left@self.right
  return z if self.groups is None else z[...,self.groups]
def objective(z,y,H,r,extra):
 valid=(y>=0)
 loss=F.cross_entropy(z,y,ignore_index=-1)
 if extra:
  b=z.softmax(-1)@H
  loss=loss-.025*((b.clamp_min(1.e-30).log()@r)*valid).sum()/valid.sum()
 return loss
@t.no_grad()
def snapshots(heads,states,H):
 u=H.sum(0)
 rows=[]
 for a in heads:
  if a.i==2:mat=t.cat([a.offset[None,:],a.offset.new_zeros(101,256)],0)[:,a.groups]
  else:
   mat=a.left@a.right
   if a.groups is not None:mat=mat[:,a.groups]
  mat=mat.double().cpu();mat-=mat.mean(1,keepdim=True)
  sv=t.linalg.svdvals(mat)
  gram=mat@H.double().cpu()
  energy=mat.square().sum()
  group=(gram.square()/u.double().cpu()).sum()
  off=a(states).double()
  rms=(off-off.mean(-1,keepdim=True)).square().mean().sqrt()
  rows.append([energy.item(),group.item(),rms.item(),*sv[:12].tolist()])
 return np.array(rows)
@t.no_grad()
def score(m,heads,proj,a,start,weight,beta,h,H,alpha,r):
 scores=[]
 for i,b in enumerate(a.split(32)):
  s=slice(i*32,i*32+len(b))
  prev=b[:,:-1].clamp_min(0)
  z,state=m(prev)
  z=z.flatten(0,1);x=features(state.flatten(0,1),proj)
  valid=(b[:,1:]>=0)&(t.arange(1,b.size(1),device=b.device)>=start[s,None])
  labels=b[:,1:].clamp_min(0).flatten()
  idx=t.arange(len(labels),device=b.device)
  c=h[labels];w=alpha[prev.flatten(),None]
  out=[]
  for j in range(9):
   raw=z if j<2 else z+heads[j-2](x)
   p=(raw*beta).softmax(-1)
   mass=p@H
   tok=F.cross_entropy(raw,labels,reduction='none')
   if j==1:
    mix=mass+w*(r-mass)
    p=p*(mix/mass)[:,h];mass=mix
    u=(raw.softmax(-1)@H)[idx,c]
    tok=tok+u.log()-(u+w[:,0]*(r[c]-u)).log()
   total=-p[idx,labels].log()
   group=-mass[idx,c].log()
   if i==0:
    t.testing.assert_close(p.sum(-1),t.ones_like(total),atol=3e-5,rtol=0)
    if j==0:conditional=total-group
    if j in [1,2,3,4]:t.testing.assert_close(total-group,conditional,atol=2e-5,rtol=0)
   out.append(t.stack([total,group,(p.argmax(-1)==labels).float(),tok],-1))
  v=t.stack(out,1).view(len(b),b.size(1)-1,36).double()
  weights=t.stack([valid,weight[s]*valid],1).double()
  g=weights@t.cat([t.ones_like(v[:,:,:1]),v],2)
  scores.append(g.reshape(8,4,2,-1).sum(1))
 return t.cat(scores).cpu().numpy()
