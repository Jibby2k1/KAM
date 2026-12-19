"""Frozen interventions on a lag-one dot decoder. Supply embedded rows on CPU in float64."""
import torch as t
labels=('N','U','C','H','V','K','W')
contrasts=('current','history','current-history','interaction','value','value-other','value-key')
def qkv(layer,x):
 return layer.qkv(layer.norm(x)).reshape(*x.shape[:2],3,3,16).permute(2,0,3,1,4).unbind(0)
def end(layer,x,y):
 h=x+layer.out(y.transpose(1,2).reshape(x.shape))
 return h+layer.ff(h)
def exchange(z,head,idx):
 tmp=z.clone()
 tmp[:,head,idx,idx-1]=z[:,head,idx,idx-2]
 tmp[:,head,idx,idx-2]=z[:,head,idx,idx-1]
 return tmp
def first(model,x):
 layer=model.body[0]
 L=x.size(1);idx=t.arange(2,L)
 q,k,v=qkv(layer,x)
 c=q@k.transpose(-1,-2)/4.
 def prob(raw):return raw.masked_fill(layer.future[:L,:L],-t.inf).softmax(-1)
 bias=layer.relative[:,:L,:L]
 a=prob(c+bias)
 aa=prob(c)
 y=a@v
 N=end(layer,x,y);U=end(layer,x,aa@v)
 V=end(layer,x,exchange(a,0,idx)@v)
 K=end(layer,x,prob(exchange(c,0,idx)+bias)@v)
 W=end(layer,x,exchange(a,1,idx)@v)
 assert all(t.equal(z[:,:2],N[:,:2]) for z in [U,V,K,W])
 return N,U,V,K,W
def mixed(model,earlier,current,trip,hist):
 # Use current Q for every row, substitute the corresponding diagonal key and
 # value without changing any of the historical keys or values.
 layer=model.body[1]
 L=current.size(1);row=t.arange(L)
 Q,K,V=trip
 _,E,F=hist
 c=Q@E.transpose(-1,-2)/4
 c[:,:,row,row]=(Q*K).sum(-1)/4.
 a=c.masked_fill(layer.future[:L,:L],-t.inf).softmax(-1)
 y=a@F+a[:,:,row,row,None]*(V-F)
 return model.body[-1](end(layer,current,y))
def literal(model,x,i,arm):
 # A single prefix, manual switch of the actual value rows for this query.
 layer=model.body[0]
 z=x[:,:i+1]
 q,k,v=qkv(layer,z)
 if arm in ('V','K','W') and i>=2:
  head=int(arm=='W')
  change=k if arm=='K' else v
  fresh=change.clone()
  fresh[:,head,i-1]=change[:,head,i-2]
  fresh[:,head,i-2]=change[:,head,i-1]
  if arm=='K':k=fresh
  else:v=fresh
 if arm=='identity':
  v=v.clone();v[:,0,i]=v[:,0,i].clone()
 raw=(q[:,:,-1:]@k.transpose(-1,-2))/4
 if arm not in ('U','C'):raw=raw+layer.relative[:,i:i+1,:i+1]
 last=end(layer,z[:,-1:],raw.softmax(-1)@v)
 before=z[:,:-1]
 if i:
  if arm in ('U','H'):
   q0,k0,v0=qkv(layer,before)
   raw0=q0@k0.transpose(-1,-2)/4
   before=end(layer,before,raw0.masked_fill(layer.future[:i,:i],-t.inf).softmax(-1)@v0)
  else:before=layer(before)
 rows=t.cat((before,last),dim=1)
 return model.body[-1](model.body[1](rows))[:,-1]
def batch(model,x):
 N,U,V,K,W=first(model,x)
 tmp=[N,U,V,K,W];vectors=[qkv(model.body[1],z) for z in tmp]
 out=[mixed(model,tmp[i],tmp[j],vectors[j],vectors[i]) for i,j in [(0,0),(1,1),(0,1),(1,0),(0,2),(0,3),(0,4)]]
 return out
def spotcheck(model,x,out,n):
 err=[]
 for j in sorted({0,1,2,3,6,int(n//2),int(n-1)}):
  if j>=n:continue
  for tag,z in list(zip(labels,out))+[('identity',out[0])]:
   ref=literal(model,x[:1],j,tag)
   err.append(float((z[:1,j]-ref).abs().max()))
 assert max(err)<1e-10, max(err)
 return len(err),max(err)
def invariants(model):
 # Identical complete rows force identical keys and values irrespective of position.
 z=t.randn(2,6,48,generator=t.Generator().manual_seed(481),dtype=t.float64)
 z[:,3]=z[:,4]
 n,u,v,k,w=first(model,z)
 assert all((a[:,5]-n[:,5]).abs().max()<1e-12 for a in [v,k,w])
 assert (u[:,5]-n[:,5]).abs().max()>1e-6
