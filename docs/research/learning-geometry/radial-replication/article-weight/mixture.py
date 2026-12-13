import numpy as np
grid=np.linspace(0.,1.,11)
def evaluate(c,n):
 assert c.shape==n.shape and c.ndim==2 and len(c)%32==0
 assert np.all((c>0)&(n>0)&(c<=1)&(n<=1))
 loglike=np.log(c[...,None]*(1-grid)+n[...,None]*grid)
 cum=np.cumsum(loglike,axis=1)
 prefix=np.zeros_like(cum);prefix[:,1:]=cum[:,:-1]
 evidence=np.logaddexp.reduce(prefix,axis=-1)
 posterior=np.exp(prefix-evidence[...,None])
 np.testing.assert_allclose(posterior.sum(-1),1,rtol=1e-11)
 share=posterior@grid
 sham=np.roll(share.reshape(-1,32,c.shape[1]),1,axis=1).reshape(c.shape)
 def loss(w):return -np.log(c*(1-w)+n*w)
 actual=loss(share)
 oracle=-cum[:,-1].max(-1)
 exact=np.log(len(grid))-np.logaddexp.reduce(cum[:,-1],axis=-1)
 np.testing.assert_allclose(actual.sum(1),exact,atol=2e-10,rtol=1e-12)
 assert np.all(exact>=oracle-1e-10) and np.all(exact<=oracle+np.log(len(grid))+1e-10)
 return actual,loss(sham),share,oracle
if __name__=='__main__':
 rng=np.random.default_rng(48603)
 c,n=rng.uniform(.00001,1,(2,64,150))
 a,b,w,o=evaluate(c,n)
 np.testing.assert_allclose(w[:,0],.5)
 for j in (0,1,15,31,63,127,149):
  x=n.copy();x[:,j:]=.001
  u,v,s,_=evaluate(c,x)
  np.testing.assert_array_equal(w[:,:j+1],s[:,:j+1])
  np.testing.assert_array_equal(a[:,:j],u[:,:j])
 x=n.copy();x[0]=.0001
 u,v,s,_=evaluate(c,x)
 np.testing.assert_array_equal(s[1:],w[1:])
 np.testing.assert_array_equal(v[2:],b[2:])
 assert np.any(v[1]!=b[1])
 np.testing.assert_allclose(evaluate(c,c)[2],.5,atol=1e-12)
 print('Synthetic prefix, article isolation, donor shift, equal-expert, normalization, evidence and regret checks passed.')
