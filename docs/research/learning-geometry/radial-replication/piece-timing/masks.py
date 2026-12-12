from pieces import table,sources,lengths
import numpy as np

def rates(rows,flags):
 hits=np.zeros((2046,150),dtype=np.int64)
 counts=np.zeros_like(hits)
 for x in rows:
  l=lengths(x[:,:-1],flags)>0
  for t in range(2,150):
   counts[:,t]+=np.bincount(x[:,t],minlength=2046)
   hits[:,t]+=np.bincount(x[l[:,t],t],minlength=2046)
 global_rate=hits.sum()/counts.sum()
 total=counts.sum(1)
 token=np.divide(hits.sum(1),total,out=np.full(2046,global_rate),where=total>0)
 return global_rate,token,(hits+16*token[:,None])/(counts+16)

def masks(x,flags,u,parameters):
 r,p,q=parameters
 g=lengths(x,flags)>0
 lag=np.zeros_like(g)
 lag[:,1:]=g[:,:-1]
 out=np.stack([g,u<r,u<p[x],lag,u<q[x,np.arange(x.shape[1])]])
 out[:,:,:2]=False
 return out

if __name__=='__main__':
 flags=table()
 data=dict(sources())
 parameters=rates([data['newsfit'],data['medfit']],flags)
 print('source, rule, % mixed, % of true positives captured, % remaining on after one step, rate shift in pp')
 for i,(name,a) in enumerate(data.items()):
  x=a[:,:-1]
  u=np.random.default_rng(48190+i).random(x.shape)
  v=masks(x,flags,u,parameters)
  np.testing.assert_array_equal(v[0],np.load('../xpiececause-v1/'+name+'-span.npy')>0)
  for j in range(1,151):
   z=x[:16].copy()
   z[:,j:]=(z[:,j:]+901)%2046
   assert np.array_equal(masks(z,flags,u[:16],parameters)[:,:,:j],v[:,:16,:j])
  for label,m in zip(['true','global','token','lag','position_token'],v):
   shift=100*(m.mean()-v[0].mean())
   print(name,label,round(m.mean()*100,3),round(100*m[v[0]].mean(),3),round(100*m[:,1:][m[:,:-1]].mean(),3),round(shift,3),'SHIFT' if abs(shift)>2 else 'ok',flush=True)
  np.save(name+'-controls.npy',v)
