from reader import *
from packed import lookup
from visible import tape
from freeze import expand,fitgate,t
def run(k):
 raw=tables(tape(k,'fit')['x'])
 v=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 m=np.array([ord(w[0])-256 for w,i in sorted(v.items(),key=lambda kv:kv[1]) if i>=2])
 mapped=[]
 for keys,c,ctx,types,totals in raw:
  u,ix=np.unique(keys//V*256+m[keys%V],return_inverse=True)
  mapped.append((u,np.bincount(ix,c),ctx,types,totals))
 def data(n):
  f=tape(k,n);x=f['x'].astype(int)
  a=np.load(k+n+'features.npz')['a']
  r,j=a[:,:2].astype(int).T
  u,b=x[r,j-1],x[r,j]
  def marginal(y):
   keys,c,_,_,total=mapped[0]
   p=(lookup(keys,c,y)+np.bincount(m)[y]*.5)/(total[0]+V/2)
   for (keys,c,ctx,types,totals),h in zip(mapped[1:],(b,u*V+b)):
    mass=lookup(ctx,totals,h);z=lookup(ctx,types,h)
    p=np.where(mass,(lookup(keys,c,h*256+y)+z*p)/np.maximum(mass+z,1),p)
   return p
  modal=a[:,22].astype(int)
  p=marginal(m[x[r,j+1]]);h=marginal(modal)
  for i in range(0,len(p),499):
   dist=probability(raw,u[i],b[i],np.arange(V))
   assert abs(dist[m==modal[i]].sum()-h[i])<1e-10
  z=expand(t.tensor(a),t.tensor(np.log(h)))
  return z,t.tensor(np.log(p)),t.tensor(a[:,2]),r
 d=[data(n) for n in ['fineweb','c4']]
 z,p,v=[t.cat([a[i] for a in d]) for i in range(3)]
 fits=[fitgate(y,p,v) for y in (z[:,:1]*0,z)]
 f=tape(k,'brown');x=f['x'].astype(int)
 i,j=np.nonzero((np.arange(x.shape[1])>=f['start'][:,None])&(x>=0))
 c=np.bincount(i,-np.log(probability(raw,x[i,j-2],x[i,j-1],x[i,j])))
 z,p,v,r=data('brown')
 out={'raw':c}
 for key,y,(w,b) in zip(['scalar','explicit'],[z[:,:1]*0,z],fits):
  g=(y@w+b).sigmoid()
  out[key]=c-np.bincount(r,t.log1p(g*(v*(-p).exp()-1)).numpy(),minlength=len(c))
 np.savez('count'+k+'.npz',**out)
 print(k,'done')
t.set_num_threads(1)
run(sys.argv[1])
