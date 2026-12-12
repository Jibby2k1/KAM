"""No trained weights. Validate signs, replay order, indexing and causality."""
import numpy as np
from binding import cfg,build,probe,panel,t
def stats(z):
    d=(z[...,0]-z[...,1]-z[...,2]+z[...,3])/4
    h=(z[...,0]-z[...,1]-z[...,4]+z[...,5])/4
    return d,h,d-h
def check(dev):
    cfg()
    assert stats(np.array([1,-1,-1,1,1,-1]))==(1,0,1)
    assert stats(np.array([1,-1,1,-1,1,-1]))==(0,0,0)
    for q in ('dot','silu'):
        for k in ('held','joss'):
            p={a:v[:5] for a,v in panel(k,dev).items()}
            m=build(8301,q,dev).eval()
            y=probe(m,p,batch=4)
            with t.no_grad():
                u=p['inputs'].flatten(0,1)
                pos=p['t'].repeat_interleave(6)
                ids=t.stack([p['V'],p['W']],1).repeat_interleave(6,dim=0)
                out,_=m(u)
                val=out[t.arange(len(u),device=dev),pos].double().log_softmax(-1).gather(1,ids)
                np.testing.assert_allclose(y,val.cpu().numpy().reshape(-1,6,2),atol=3e-6,rtol=1e-6)
                u[t.arange(128,device=dev)[None,:]>pos[:,None]]=2045
                np.testing.assert_array_equal(y,probe(m,p,batch=4))
            print('fixture passed',q,k,dev)
if __name__=='__main__':
    import sys
    check(sys.argv[1])
