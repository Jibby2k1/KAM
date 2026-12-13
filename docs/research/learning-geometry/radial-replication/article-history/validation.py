from history import *
rng=np.random.default_rng(48606)
for size in [1024,1536]:
 c,n=arrange(*rng.uniform(.0001,.99,(2,size,150)),0)
 out,path=compare(c,n,.35)
 assert out.shape==(size//64,11)
 a=n.copy();a[:,32:,50:]=.6
 alt,other=compare(c,a,.35)
 np.testing.assert_array_equal(path[:,:,[0,2]],other[:,:,[0,2]])
 np.testing.assert_array_equal(path[:,:51],other[:,:51])
 np.testing.assert_allclose(out[:,0]-out[:,5],out[:,8]/4-out[:,9],atol=1e-12)
 np.testing.assert_allclose(compare(c,c,.35)[0][:,8:],0,atol=1e-12)
 print(size,'causal partition, direction and loss identity passed')
