import numpy as np
p=np.load('tokens.npz')
for name,data in [('fit',p['x']),('held',p['held'].reshape(2,-1,38))]:
 for i,x in enumerate(data):
  q=x[:,33:]
  r=x[:,:32].reshape(-1,4,8)
  bits=(r[:,:,6]-17)*2-1
  same=r[:,:,2:5]==q[:,None,2:]
  count=same.sum(-1)
  correct=p['y']
  assert np.array_equal(bits[np.arange(len(r)),count.argmax(1)],correct)
  assert np.all(np.sort(count,axis=1)==np.array([i,i,i,3]))
  print(name,i)
  for temp in [.5,.55,1.]:
   m=(np.exp(temp*count)*bits).sum(1)*correct
   print(temp,(m>0).mean(),(m>0).reshape(-1,16,4).all(1).mean())
   assert np.all(m>0)==(temp>np.log(3)/(3-i))
  for k in range(3):
   # Group by assignment and observed character of the query. Give the reader the complete ordered records.
   groups=np.concatenate([x[:,:32],q[:,k+2:k+3]],1)
   _,idx=np.unique(groups,axis=0,return_inverse=True)
   n=np.bincount(idx);ones=np.bincount(idx,weights=correct>0)
   assert np.all(n==1+i)
   acc=np.maximum(n-ones,ones).sum()/n.sum()
   assert acc==[1,.75][i]
   print('slot',k,'best accuracy',acc,'strict ceiling',1/(i+1),'conditional bits',np.mean(ones*2==n))
