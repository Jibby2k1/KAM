from experiment import *
from analyze_util import save
def run_parts(pair):
 m,seed=pair;name=f'{m}-{seed}-C.npz'
 rows=[]
 with np.load(root/name) as f,np.load('fits/'+name) as z:
  for i,s in enumerate(sources):
   data=f[f'prefix{i}'];g=data[:,195]-data[:,1]
   read=lambda k:z[str(i)+k]
   h=read('H');v=read('delta');d=h-v
   scale=1000/np.log(2)/data[:,196].sum()
   rate=lambda a:gain(a,g).sum()*scale
   avg=v.mean()
   mix=0.
   for j in range(0,len(g),128):
    sl=slice(j,j+128)
    mix+=gain(d[sl,None]+v[None,:],g[sl,None]).mean(1).sum()*scale
   base=rate(d);mean=rate(d+avg);full=rate(h)
   np.testing.assert_allclose([full,base],read('scores')[:2].sum(1)*scale,atol=1e-9)
   parts=[mean-base,mix-mean,full-mix]
   np.testing.assert_allclose(sum(parts),full-base,atol=1e-9)
   rows.append(dict(model=m,seed=seed,source=s,offset=avg,sd=v.std(),full=full,drop=base,mean=mean,permuted=mix,deviation=rate(h-avg),average=parts[0],variation=parts[1],pairing=parts[2],total=full-base))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4) as pool:rows=sum(pool.map(run_parts,[(m,s) for s in range(46101,46110) for m in models]),[])
 save('parts',rows)
 for m in models:
  for s in sources:
   r=[u for u in rows if u['source']==s and u['model']==m]
   print(m,s,*(round(float(np.mean([u[k] for u in r])),4) for k in ['offset','sd','average','variation','pairing','total']))
