from online import protect,t
t.manual_seed(225)
t.set_num_threads(1)
for n in [1,2,20,150]:
 for scale in [.1,1,30]:
  g=t.arange(19)%3==1
  x=t.randint(0,19,(12,n+1));x[0]=0;x[1]=1
  z=t.randn(12,n,19,dtype=t.double)*scale
  lp=protect(z,x[:,:-1],g)
  assert lp.logsumexp(-1).abs().max()<1e-10
  a=z.log_softmax(-1)
  y=x[:,1:]
  val=lambda logp:logp.gather(-1,y[...,None]).squeeze(-1).sum(-1)
  b=t.empty_like(lp)
  for i in range(n):
   prefix=g[x[:,:i+1]]
   for c in [g,~g]:
    mass=((prefix if c is g else ~prefix).double().sum(1)+.5)/(i+2)
    b[:,i,c]=z[:,i,c].log_softmax(-1)+mass.log()[:,None]
  truth=t.logaddexp(val(a),val(b))-t.tensor(2.,dtype=t.double).log()
  t.testing.assert_close(val(lp),truth,rtol=1e-11,atol=1e-10)
  for k in {1,n,max(1,n//2)}:
   t.testing.assert_close(lp[:,:k],protect(z[:,:k],x[:,:k],g),rtol=1e-11,atol=1e-10)
print('144 synthetic sequences. Normalization, all-one-group prefixes, future truncation and mixture likelihood passed.')
