from reader import *
def mapping(k):
 v=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 return [bytes(ord(c)-256 for c in w) for w,j in sorted(v.items(),key=lambda kv:kv[1]) if j>=2]
def raw(k,n):
 v=mapping(k)
 f=np.load(k+n+'.npz')
 return [(b''.join(v[j] for j in r[:s]),v[r[s]][0]) for r,s in zip(f['x'],f['start'])]
def project(t,k,n):
 f=np.load(k+n+'.npz')
 v=mapping(k)
 m=np.array([s[0] for s in v])
 a,b,y=[f['x'][np.arange(3072),f['start']-i].astype(int) for i in (2,1,0)]
 y=m[y]
 keys,c,_,_,total=t[0]
 p=(np.bincount(m[keys],c,minlength=256)+np.bincount(m)/2)[y]/(total[0]+V/2)
 for (keys,c,ctx,types,totals),h in zip(t[1:],(b,a*V+b)):
  key=keys//V*256+m[keys%V]
  u,ix=np.unique(key,return_inverse=True)
  hit=lookup(u,np.bincount(ix,c),h*256+y)
  d=lookup(ctx,types,h);mass=lookup(ctx,totals,h)
  p=np.where(mass,(hit+d*p)/np.maximum(1,d+mass),p)
 for i in range(0,len(y),199):
  dist=probability(t,a[i],b[i],np.arange(V))
  assert abs(p[i]-dist[m==y[i]].sum())<1e-12
 return p
if __name__=='__main__':
 out={}
 for k in 'WSF':
  t=tables(np.load(k+'fit.npz')['x'])
  out[k]=np.stack([project(t,k,n) for n in names])
 for n in names:
  w=raw('W',n)
  assert w==raw('S',n)==raw('F',n)
  votes=[]
  for p,y in w:
   match=[j for j in range(4,len(p)) if p[j-4:j]==p[-4:]]
   assert bool(match)==(p[-4:] in p[:-1])
   m=len(match)
   votes.append([m,sum(p[j]==y for j in match)/max(1,m),sum(p[(j+len(p)//2)%len(p)]==y for j in match)/max(1,m)])
  out[n]=np.array(votes)
  print(n,sum(out[n][:,0]>0),flush=True)
 np.savez('reference.npz',**out)
