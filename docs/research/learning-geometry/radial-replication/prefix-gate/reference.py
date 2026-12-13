"""Run from the budget directory. Fixed two-token count reference."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
V=2046
def data(name):
 folder='../xpiecemarginal-v1' if name=='dev' else '../xradial-scale-v1'
 p=Path(folder)/(name+'.npy')
 expected={line.split()[1]:line.split()[0] for line in Path('shared.sha256').read_text().splitlines()}
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected[p.name]
 return np.load(p).astype(np.int64)
def fit(w):
 base=np.bincount(w[:,1:].ravel(),minlength=V)+.5
 counts=np.bincount((w[:,:-1]*V+w[:,1:]).ravel(),minlength=V*V).reshape(V,V)
 q=counts+np.maximum(1,2*(counts>0).sum(1))[:,None]*(base/base.sum())
 q/=q.sum(1,keepdims=True)
 keys,num=np.unique((w[:,:-2]*V+w[:,1:-1])*V+w[:,2:],return_counts=True)
 ptr=np.r_[0,np.cumsum(np.bincount(keys//V,minlength=V*V))]
 return q,keys%V,num,ptr

def prepare(w,model):
 q,token,count,ptr=model
 c=w[:,:-1].copy(); c[:,1:]+=V*w[:,:-2]
 c[:,0]+=V*V
 u,idx,n=np.unique(c.ravel(),return_inverse=True,return_counts=True)
 prefix=u%V
 left=ptr[np.minimum(V*V,u)]
 length=ptr[np.minimum(V*V,u+1)]-left
 r=np.repeat(np.arange(len(u)),length)
 k=left[r]+np.arange(len(r))-np.repeat(np.cumsum(length)-length,length)
 j=token[k]
 norm=np.maximum(1,2*length)
 lam=norm/(norm+np.bincount(r,weights=count[k],minlength=len(u)))
 old=q[prefix[r],j]
 new=old+count[k]/norm[r]
 y=w[:,1:].ravel()
 val=q[prefix[idx],y].copy()
 lookup=r*V+j
 pos=np.minimum(lookup.searchsorted(idx*V+y),len(lookup)-1)
 hit=lookup[pos]==idx*V+y
 val[hit]=new[pos[hit]]
 logval=np.log(val)
 def logits(beta):
  z=q**beta
  a=old**beta;b=new**beta
  add=lambda d:np.bincount(r,weights=d,minlength=len(u))
  Z=z.sum(1)[prefix]+add(b-a)
  grad=(z*np.log(q)).sum(1)[prefix]+add(b*np.log(new)-a*np.log(old))
  return (np.log(Z[idx])-beta*logval).reshape(w.shape[0],-1), (n@(grad/Z))/n.sum()-logval.mean()
 def ranks():
  rows=[]
  for start in range(0,len(u),512):
   end=min(start+512,len(u))
   mat=q[prefix[start:end]].copy()
   place=slice(*r.searchsorted([start,end]))
   mat[r[place]-start,j[place]]=new[place]
   mat*=lam[start:end,None]
   np.testing.assert_allclose(mat.sum(1),1,atol=1e-12,rtol=0)
   m=np.flatnonzero((idx>=start)&(idx<end))
   for b in range(0,len(m),1024):
    sel=m[b:b+1024];p=mat[idx[sel]-start]
    tr=p[np.arange(len(sel)),y[sel],None]
    rows.append(1+((p>tr)|((p==tr)&(np.arange(V)<y[sel,None]))).sum(1))
  return np.concatenate(rows)
 return logits,ranks
def solve(fn):
 lo,hi=.5,2.
 if fn(lo)[1]>=0:return lo
 if fn(hi)[1]<=0:return hi
 for _ in range(12):
  mid=(lo+hi)/2
  if fn(mid)[1]<0:lo=mid
  else:hi=mid
 return (lo+hi)/2
def main():
 w=np.vstack([data('newsfit'),data('medfit')])
 assert w.shape==(32768,151)
 model=fit(w)
 dev=data('dev')
 cost,_=prepare(dev,model)
 beta=solve(cost)
 print('Development beta',beta,flush=True)
 if '--dev' in sys.argv:test=dev[:64]
 else:
  assert Path('decision.log').is_file() and Path('audit.log').is_file()
  test=np.load('fresh.npy').astype(np.int64)
 assert len(test) in (64,1024)
 loss,rank=prepare(test,model)
 sys.path.insert(0,'../xpieceresid-v1')
 from independent import context_reference
 raw=loss(1.)[0]
 np.testing.assert_allclose(raw,context_reference(w,test)[1],rtol=0,atol=3e-14)
 r=rank();cal=loss(beta)[0]
 assert r.size==test.shape[0]*150 and np.isfinite(cal).all()
 result=dict(beta=beta,targets=r.size,raw=raw.mean(),cal=cal.mean(),ppl=np.exp(cal.mean()),raw_ppl=np.exp(raw.mean()),accuracy=(r==1).mean(),logrank=np.log(r).mean(),mrr=(1/r).mean())
 print(json.dumps(result))
 if '--dev' not in sys.argv:Path('counts/scores.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
