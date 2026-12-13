import numpy as np,hashlib,csv
from pathlib import Path
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def save(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 endpoints=[0,32,128,512,1024,1536,2048]
 rows=[];checks=[]
 for arm in 'IR':
  for seed in range(46101,46110):
   p=Path('receipts')/f'radial-{seed}-{arm}.npz'
   with read(p) as d,read(Path('../xpieceturn-v1')/p) as prev:
    assert set(prev.files)|{'stages','errors'}==set(d.files)
    for key in prev.files:np.testing.assert_array_equal(d[key],prev[key])
    e=d['errors']
    v=d['stages']
    assert v.shape==(2048,7,4) and e.shape==(2048,3)
    assert np.isfinite(v).all() and np.isfinite(e).all()
    assert (e[:,:2].max(0)<=[1e-5,2e-7]).all()
    np.testing.assert_allclose(v[:,:,0]+v[:,:,1]-2*v[:,:,2],v[:,:,3],atol=1e-17,rtol=1e-8)
    np.testing.assert_allclose(v[:,0,:3],prev['tap'][:,:,-3:].sum(1)[:,[0,2,1]],atol=1e-12,rtol=1e-9)
    checks.append(dict(arm=arm,seed=seed,projection=e[:,0].max(),weight=e[:,1].max(),clipped=(e[:,2]<1).sum()))
    for lo,hi in zip(endpoints,endpoints[1:]):
     for label,(x,y,xy,diff) in zip('GCVHMWF',v[lo:hi].sum(0)):
      rows.append(dict(arm=arm,seed=seed,start=lo,end=hi,stage=label,loss=1-xy/np.sqrt(x*y),relative=np.sqrt(2*diff/(x+y)),rms_change=np.sqrt(diff/(hi-lo)),norm_x=np.sqrt(x/(hi-lo)),norm_y=np.sqrt(y/(hi-lo))))
 save('stages',rows);save('checks',checks)
 print('max errors',*[max(r[k] for r in checks) for k in ('projection','weight')], 'clipped',sum(r['clipped'] for r in checks))
 def get(a,k,f='loss'):
  return np.array([r[f] for r in rows if r['arm']==a and r['stage']==k and r['end']==2048])
 for k in 'GCVHMWF':
  print(k,*[f'{get(a,k,f).mean():.9f}' for f in ('loss','relative','rms_change') for a in 'IR'])
 c,w,v,m=[np.stack([get(a,k) for a in 'IR']) for k in 'CWVM']
 rng=np.random.default_rng(49202);ix=rng.integers(0,9,(200000,9))
 out=[]
 for key,u in zip(['I_CW','R_CW','I_VM','R_VM','RI_W','attenuation'],[*(c-w),*(v-m),w[1]-w[0],(c-w)[1]-(c-w)[0]]):
  lo,hi=np.quantile(u[ix].mean(1),[.025/6,1-.025/6])
  decision='win' if lo>0 and sum(u>0)>=8 else 'loss' if hi<0 and sum(u<0)>=8 else 'unresolved'
  out.append(dict(metric=key,estimate=u.mean(),lo=lo,hi=hi,wins=sum(u>0),decision=decision))
  print(key,u.mean(),lo,hi,sum(u>0),decision)
 save('tests',out)
if __name__=='__main__':main()
