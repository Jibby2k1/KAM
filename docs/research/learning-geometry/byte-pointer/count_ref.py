from reader import *
from packed import lookup
names=names+['joss']
def path(k,n):return Path(k+n+'.npz') if n=='joss' else Path('../xbyte-neural-v1')/(k+n+'.npz')
def score(k):
 t=tables(np.load(path(k,'fit'))['x'])
 v=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 m=np.array([ord(w[0])-256 for w,i in sorted(v.items(),key=lambda kv:kv[1]) if i>=2])
 mappings=[]
 for keys,c,ctx,types,totals in t:
  u,ix=np.unique(keys//V*256+m[keys%V],return_inverse=True)
  mappings.append((u,np.bincount(ix,c),ctx,types,totals))
 out={}
 for n in names:
  f=np.load(path(k,n))
  x=f['x'].astype(int)
  r,j=np.nonzero((np.arange(x.shape[1])>=f['start'][:,None])&(x>=0))
  a,b,y=x[r,j-2],x[r,j-1],x[r,j]
  ty=m[y];p=probability(t,a,b,y)
  keys,c,_,_,tot=mappings[0]
  byte=(lookup(keys,c,ty)+np.bincount(m)[ty]/2)/(tot[0]+V/2)
  for (keys,c,ctx,types,totals),h in zip(mappings[1:],(b,a*V+b)):
   z=lookup(ctx,types,h);mass=lookup(ctx,totals,h)
   hit=lookup(keys,c,h*256+ty)
   byte=np.where(mass,(hit+z*byte)/np.maximum(1,mass+z),byte)
  for i in range(0,len(y),2500):
   dist=probability(t,a[i],b[i],np.arange(V))
   np.testing.assert_allclose(dist[m==ty[i]].sum(),byte[i],atol=1e-12,rtol=0)
  w=np.load(k+n+'vote.npz')['v'][r,j-1].astype(float)
  delta=np.log1p(.30*w[:,0]*(w[:,1]/byte-1))
  assert (p*np.exp(delta)<=1+1e-8).all()
  out[n]=np.stack([np.bincount(r,-np.log(p)),np.bincount(r,-np.log(p)-delta)],1)
  print(k,n,(out[n].sum(0)/f['size'][:,1].sum()/np.log(2)).round(5),flush=True)
 np.savez('count'+k+'.npz',**out)
if __name__=='__main__':score(sys.argv[1])
