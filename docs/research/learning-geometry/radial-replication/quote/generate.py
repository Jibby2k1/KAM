import numpy as np
a=np.load('../xradial-scale-v1/newsheld.npy')[:16384]
i,j=np.where(a[:,1:]==39);j+=1
assert len(i)==11670
ix=np.random.default_rng(51827).choice(len(i),5835,replace=False)
np.save('positions.npy',np.stack([i[ix],j[ix]]))
print(len(np.unique(i[ix])),'affected documents')
