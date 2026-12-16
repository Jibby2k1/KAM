from engine import *
def slow(x,a):
 H=np.zeros((16,16));s=0.
 for i,j in zip(x,x[1:]):
  s+=np.log((H[i,j]+a)/(H[i].sum()+16*a));H[i,j]+=1
 return s
def ref(x):
 n=[];s=[];f=[]
 for a in [.25,2.]:
  n.append(slow(x,a))
  for k in cuts:
   pre=slow(x[:k+1],a)
   s.append(pre+slow(x[k:],a));f.append(pre+slow(x[k:],2.25-a))
 return np.array([lse(v)-np.log(len(v)) for v in [n,s,f]])
x,_=paths(908,10)
z=compute(x)
for j in [1,17,32,49,64]:
 for i in range(3):
  assert abs(z[i,j]-ref(x[i,:j+1])).max()<1e-10
 q=x.copy();q[:,j:]=(q[:,j:]+1)%16
 assert np.array_equal(z[:,:j],compute(q)[:,:j])
 a=np.repeat(x,16,axis=0);a[:,j]=np.tile(np.arange(16),len(x))
 b=compute(a)
 for p in np.load('p.npy').reshape(-1,3):
  assert abs(np.exp(-score(b,p)[:,j-1]).reshape(-1,16).sum(1)-1).max()<1e-10
print('checks passed')
