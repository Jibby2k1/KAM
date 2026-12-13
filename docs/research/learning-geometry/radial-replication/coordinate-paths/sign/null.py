import torch as t
def controls(z,u,random):
 # z is whitened [batch, dim], u is a whitened unit vector, random [k, dim]
 c=z@u
 q=z-c[:,None]*u
 r=q.norm(dim=1)
 eligible=(r>=c.abs())&(r>0)
 b=q/r.clamp_min(1.e-14)[:,None]
 a=(c/r.clamp_min(1.e-14)).clamp(-1,1)
 g=random-(random@u)[:,None]*u
 v=g[None,:,:]-(b@g.T)[:,:,None]*b[:,None,:]
 eligible=eligible&(v.norm(dim=2).amin(dim=1)>1.e-12)
 v=t.nn.functional.normalize(v,dim=2)
 center=(a[:,None]*b)[:,None,:]
 width=(1-a.square()).clamp_min(0).sqrt()[:,None,None]
 return eligible,center+width*v,center-width*v
if __name__=='__main__':
 t.set_num_threads(1);t.manual_seed(48104);t.set_default_dtype(t.float64)
 z=t.randn(512,192);u=t.randn(192);u=u/u.norm()
 z[0]=u;z[1]=0;z[2]=z[2]-(z[2]@u)*u
 keep,v,w=controls(z,u,t.randn(16,192))
 assert not keep[:2].any() and keep[2:].all()
 c=z@u
 target=z-c[:,None]*u
 for d in (v,w):
  new=z[:,None,:]-c[:,None,None]*d
  assert (d[keep]@u).abs().max()<1.e-12
  assert ((new-z[:,None,:]).norm(dim=2)-c.abs()[:,None])[keep].abs().max()<1.e-12
  assert (new.norm(dim=2)-target.norm(dim=1)[:,None])[keep].abs().max()<1.e-12
  assert ((new@u)-c[:,None])[keep].abs().max()<1.e-12
 print('510 feasible states x 32 controls passed. Collinear and zero state excluded.')
