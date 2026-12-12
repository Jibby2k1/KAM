import numpy as np
f=np.load('aggregate.npz')
z=f['held'];fit=f['fit'];joint=f['pairs']
rng=np.random.default_rng(57712)
s=rng.multinomial(32,np.ones(32)/32,size=30000)/32
w=rng.multinomial(64,np.ones(64)/64,size=30000)/64
def lower(x):
 return np.quantile(np.einsum('bs,bf,sf->b',s,w,x),.05/7)
print('decoder, pooled, train strict, distinct strict, paired strict, accuracy, loss, tie, joint, median, failed starts')
for i in range(2):
 for j in range(2):
  a=z[i,:,j,:,-1].mean((0,2))
  m=z[i,:,j,1,-1,:,2].mean(-1)
  print(i,j,np.round([fit[i,:,j,-1,2].mean(),*a[:,2],a[1,0],a[1,1],a[1,3],joint[i,:,j,-1].mean(),np.median(m),(m<.5).sum()],6))
 x=z[i,:,1,:,-1,:,2]-z[i,:,0,:,-1,:,2]
 lo=np.array([lower(d) for d in x.transpose(1,0,2)])
 print('pool gains',x.mean((0,2)),'lower',lo,'pass',np.all(lo>[-.02,.1]) and z[i,:,1,1,-1,:,2].mean()>=.9)
d=z[1,:,1,:,-1]-z[0,:,1,:,-1]
x=[d[:,0,:,2],d[:,1,:,2],-d[:,1,:,1]]
lo=np.array([lower(a) for a in x])
print('pooled radial gains distinct, paired, loss',np.mean(x,(1,2)),'lower',lo,'pass',np.all(lo>[-.02,.01,0]))
print('per start paired strict, raw dot, pooled dot, raw radial, pooled radial')
print(z[:,:,:,1,-1,:,2].mean(-1).transpose(1,0,2).reshape(32,4).round(4))
