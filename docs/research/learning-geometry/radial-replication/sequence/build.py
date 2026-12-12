from control import *
def pack(x,v):
 a=x%16
 sep=np.full_like(a[:,:4,:1],16)
 r=np.concatenate([a[:,:4],sep,17+((v[:,:,None]+1)/2).astype(int),sep+3],-1)
 return np.column_stack([r.reshape(len(a),-1),np.full(len(a),20),a[:,4]])
def allbits(x):
 x=np.repeat(x,16,axis=0)
 v=np.tile(V,(len(x)//16,1))
 y=v[(x[:,:4]==x[:,4:]).all(-1)]
 return pack(x,v),y
def verify(x,y):
 records=x[:,:32].reshape(-1,4,8)
 matches=(records[:,:,:5]==x[:,None,-5:]).all(2)
 assert (matches.sum(1)==1).all()
 assert np.array_equal(2*(records[:,:,6][matches]-17)-1,y)
trainx=np.stack([pack(xx,vv),pack(xx,isolated)])
assert (np.sum(trainx[0]!=trainx[1],1)<=1).all()
for x in trainx:verify(x,yy)
held,y=allbits(X)
verify(held,y)
assert len(held)==8192 and (y.reshape(-1,16).sum(1)==0).all()
fit,fy=allbits(xx[np.arange(0,len(xx),16)])
verify(fit,fy)
assert len(set(map(bytes,held))&set(map(bytes,trainx.reshape(-1,38))))==0
np.savez('tokens.npz',x=trainx,y=yy,held=held,label=y,fit=fit,fy=fy)
print(trainx.shape,held.shape,fit.shape)
