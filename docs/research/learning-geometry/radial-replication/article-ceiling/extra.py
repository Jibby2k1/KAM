from base import *
def extra(v,coef,ref):
 c,n,b=v[:,:3].T
 a,d=coef[:2]
 u,w=ref[:2]
 mix=lambda p,r:-((1-r)*p+r*n).log()
 alt=t.stack([mix(b,a),mix(c,d),mix(c,u),mix(b,w),mix(b,.5)],1)
 z=coef[10]+((v[:,3:]-coef[2:6])/coef[6:10])@coef[11:]
 p=z.sigmoid()
 h=(v[:,3]*2).long()
 k=v[:,6].expm1().round().long()
 g=t.bucketize(k,t.tensor([0,1,7,31,127]))
 ix=6*h+g
 assert ix.max()<96
 rows=t.stack([t.ones_like(c),2*(n-c)/(n+c),p,mix(c,p)-mix(c,a),v[:,3],v[:,6]],1)
 bins=t.zeros((96,6),dtype=v.dtype).index_add_(0,ix,rows)
 return alt,bins
