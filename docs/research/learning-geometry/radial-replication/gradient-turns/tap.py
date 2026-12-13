import torch as t
fields='n cos turn obtuse opposite sign residual y2 turned_y2 x_zero y_zero x_zero32 y_zero32 mass zero32_mass zero_mass mass_turn zero_incoming xx xy yy'.split()
@t.no_grad()
def tap(x,y,k,h,mass):
 def dot(a,b):return (a*b).sum(-1)
 def mul(v):
  w=v.transpose(1,2).reshape(-1, v.size(1)*v.size(-1))
  return (w.T@h.flatten(0,1)).reshape(v.size(1),-1).double()
 px,py=mul(x),mul(y)
 zx=x.norm(dim=-1)==0
 zy=y.norm(dim=-1)==0
 x,y,k=x.double(),y.double(),k.double()
 a,b=dot(x,x),dot(y,y)
 den=(a*b).sqrt()
 den=t.where(den>0,den,t.ones_like(den))
 cos=dot(x,y)/den
 turn=cos<2**-.5
 turn=turn & (a>0) & (b>0)
 ab=dot(x,k)*dot(y,k)/dot(k,k).clamp_min(1e-200)
 sign=(-2*ab).clamp_min(0)/den
 stats=[t.ones_like(a),cos,turn,cos<0,ab<0,sign,1-cos-sign,b,turn*b,a==0,b==0,zx,zy,mass,zy*mass,(b==0)*mass,turn*mass,mass==0]
 return t.stack([u.sum((0,2),dtype=t.float64) for u in stats]+[dot(px,px),dot(px,py),dot(py,py)],1)
