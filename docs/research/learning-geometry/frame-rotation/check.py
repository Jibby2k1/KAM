from study import X,Y,G,L,rot,init,np,t
import csv
with np.load('raw.npz') as f:raw=dict(f)
def forward(w,z):
 h=w[:,5:].reshape(-1,2,3)
 dot=lambda a:np.einsum('bj,btj->bt',a[:,:2],z)+a[:,2,None]
 return dot(w[:,:3])+w[:,3,None]*np.abs(dot(h[:,0]))+w[:,4,None]*np.abs(dot(h[:,1]))
for key in ['I','O','P','X']:
 for version in '01':
  k=key+version;paths=raw[k+'path']
  for a in paths:np.testing.assert_allclose(a[0],init(key).numpy(),atol=1e-14,rtol=0)
  results=[]
  for path in paths:
   final=path[-1]
   nll=np.logaddexp(0,-Y.numpy()*forward(final,X.numpy())).mean(1)
   predictions=[]
   for bs in np.array_split(final,24):predictions.append(forward(bs,G.numpy())*L.numpy())
   results.append((nll,np.concatenate(predictions)))
  (l,u),(r,v)=results
  arr=np.column_stack([*((a>0).reshape(384,-1,4).all(-1).mean(1) for a in (u,v)),((u>0)!=(v>0)).mean(1),np.abs(u).min(1),np.abs(v).min(1),l,r])
  np.testing.assert_allclose(arr,raw[k].reshape(384,7),atol=1e-10,rtol=0)
  print(k,'verified')
rows=list(csv.DictReader(open('effects.csv')))
rng=np.random.Generator(np.random.PCG64(81880))
a=rng.multinomial(12,np.ones(12)/12,size=50000)
b=rng.multinomial(32,np.ones(32)/32,size=50000)
assert len(rows)==6
for row in rows:
 first,second=row['contrast'].split('-');j=int(row['rotated'])
 opt='0' if row['optimizer']=='Adam' else '1'
 x=raw[first+opt][...,j]-raw[second+opt][...,j]
 lo,hi=np.percentile(((a@x)*b).sum(1)/384,[2.5/6,100-2.5/6])
 m=x.mean();p=sum(x.mean(1)>0)
 np.testing.assert_allclose([m,lo,hi,p,int(m>=.05 and p>=10 and lo>0)],[float(row[n]) for n in ['gain','lower','upper','positive_samples','pass']],atol=1e-12,rtol=0)
print('all 6 verified')
