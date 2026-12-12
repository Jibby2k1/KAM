from study import *
@t.no_grad()
def components(m,a,h,beta,freq,links):
 out=[]
 for row in a[768:].split(32):
  y=row[:,1:];valid=y>=0
  token=y.clamp_min(0);byte=h[token]
  z=m(row[:,:-1].clamp_min(0))[0]*beta
  full=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').reshape(y.shape).double()
  z=z.double()
  sub=z.masked_fill(h[None,None,:]!=byte[:,:,None],-t.inf)
  cost=(z.logsumexp(-1)-sub.logsumexp(-1))*valid
  assert (cost<=full+2e-5).all()
  rare=freq[token]<128
  novel=links[row[:,:-1].clamp_min(0)*2046+token]==0
  upper=(byte>=65)&(byte<=90)
  punct=((byte>=33)&(byte<=47))|((byte>=58)&(byte<=64))|((byte>=91)&(byte<=96))|((byte>=123)&(byte<=126))
  indicators=t.stack([~rare&~novel,~rare&novel,rare&~novel,rare&novel,upper,punct,valid],-1)&valid[:,:,None]
  assert (indicators[:,:,:4].sum(-1)==valid).all()
  vals=t.stack([valid.double(),full,cost,full-cost],-1)
  out.append((indicators[:,:,:,None]*vals[:,:,None,:]).sum(1))
 return t.cat(out).reshape(576,4,7,4).sum(1).cpu().numpy()
def counters(tape):
 left=tape[:,:-1];right=tape[:,1:];valid=right>=0
 counts=np.bincount(right[valid],minlength=2046)
 pair=np.bincount((2046*left+right)[valid],minlength=2046**2)
 assert counts.sum()==pair.sum()==2462995 and (pair>0).sum()==66402
 return counts,pair
