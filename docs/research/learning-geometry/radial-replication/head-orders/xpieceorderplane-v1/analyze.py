from tracks import x,np
import itertools,csv
steps=[0,32,128,512,1024,1536,2048]
names=['dot','radial']
B=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
z=x@B.T
np.testing.assert_allclose(z@B,x-x.mean(-1,keepdims=True),atol=2e-15)
def centered(y):return y-y.mean(axis=1,keepdims=True)
def stats(v,w):
 a,b=centered(v),centered(w)
 e=np.sum(a*a)
 energy=np.sum(b*b)
 assert energy>0
 own=np.sum((v-w)**2,axis=-1).mean()
 other=np.mean([np.sum((v[:,i]-w[:,j])**2,-1) for i,j in itertools.permutations(range(4),2)])
 score=(other-own)/(2*energy/(3*len(w)))
 aligned=np.sum(a*b)
 np.testing.assert_allclose(score,aligned/energy,atol=2e-11)
 shuffled=np.array([np.sum(a*b[:,p,:])/energy for p in itertools.permutations(range(4))])
 np.testing.assert_allclose(shuffled.mean(),0,atol=1e-12)
 return dict(shared_fraction=1-e/np.sum(v*v),own_mse=own,other_mse=other,progress=score,cosine=aligned/np.sqrt(e*energy) if e else None,order_rms_ratio=np.sqrt(e/energy),permutations_ge=int((shuffled>=shuffled[0]-1e-12).sum()))
rows=[]
for i,l,t in np.ndindex(2,2,7):
 for seed in range(-1,6):
  ix=slice(None) if seed<0 else slice(seed,seed+1)
  y=z[i,ix,:,:,l]
  r=stats(y[:,:,t],y[:,:,-1])
  if t==0:assert r['cosine'] is None and abs(r['progress'])<1e-10
  if t==6:assert abs(r['progress']-1)<1e-10
  rows.append(dict(scorer=names[i],layer=l+1,update=steps[t],start='all' if seed<0 else seed+50111,remote_mean=x[i,ix,:,t,l].mean(),**r))
  if seed<0 and t in (0,1,2,6):print(names[i],l+1,steps[t],*(round(v,4) if v!=None else '-' for v in [r[k] for k in ['shared_fraction','progress','cosine','order_rms_ratio','permutations_ge']]))
with open('summary.csv','w') as f:
 out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
np.save('plane.npy',z)
