from bounds import *
from decimal import Decimal as Dec,getcontext
getcontext().prec=58
s=Enclose()
rng=np.random.default_rng(41)
for i in np.r_[0,B,rng.integers(0,B,size=100)]:
 v=(1+Dec(int(i))/B).ln()*T
 a,b=map(int,s.table[i]);assert a<=v<=b
for i in np.r_[0,40*B,rng.integers(0,40*B,size=100)]:
 v=(-Dec(int(i))/B).exp()*U
 a,b=map(int,s.exp[i]);assert a<=v<=b
for trial in range(60):
 n=3+trial;v=7+trial%9
 y=rng.integers(0,v-1,size=n)
 if trial==2:y[:]=0
 z=rng.normal(size=(n,v))*[1,3,35][trial%3]
 if trial in [0,2,3]:z[:]=z[0]
 w=np.broadcast_to(np.bincount(y,minlength=v)/n,(n,v))
 counts=np.floor(D*w).astype('int64')
 l,*_=s.dual(z,y,counts)
 bias=rng.normal(size=v)
 for b in [np.zeros(v),bias]:
  q=z+b
  lo,hi=s.fixed(q,y)
  truth=sum((sum(Dec(float(x)).exp() for x in row).ln()-Dec(float(row[k]))) for row,k in zip(q,y))
  assert lo<=truth*T<=hi and l<=hi
 active=np.bincount(y,minlength=v)>0
 corr=np.full(v,np.iinfo(np.int64).min,dtype='int64')
 corr[active]=np.floor(B*(np.log(np.bincount(y,minlength=v)[active])-z[0,active])).astype('int64')
 lo,hi=s.fixed(z,y,corr);assert l<=hi
 if trial in [0,2,3]:assert (hi-l)/(T*n)<.0002
print('60 cases passed including absent IDs and a singleton support. 204 directed table checks passed.')
