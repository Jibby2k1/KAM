import numpy as np
def orders():
 a=np.random.default_rng(123508).permutation(32768).reshape(1024,32)
 return np.stack([a,np.roll(a,512,axis=0)])
def rates():
 j=np.arange(1024)
 old=np.where(j<32,.002*(j+1)/32,np.where(j<512,.0011+.0009*np.cos(np.pi*(j+1-32)/480),.00011+.00009*np.cos(np.pi*(j+1-512)/512)))
 ramp=np.minimum(1,(j+1)/32)
 return old.sum()*ramp/ramp.sum()
if __name__=='__main__':
 a=orders();lr=rates()
 for order in a:
  assert np.array_equal(np.sort(order.flatten()),np.arange(32768))
  assert len(set(order[128:384].ravel())&set(order[640:896].ravel()))==0
 for i in range(2):np.testing.assert_array_equal(a[i,128:384],a[1-i,640:896])
 assert len(np.unique(lr[32:]))==1
 print('Both orders contain 32,768 unique prefixes. Each of 8,192 early intervention and recovery rows recurs in identical position relative to the late switch in the opposite order.')
 print('Flat rate',lr[-1],'total rate',lr.sum(),'window sum',lr[128:256].sum())
