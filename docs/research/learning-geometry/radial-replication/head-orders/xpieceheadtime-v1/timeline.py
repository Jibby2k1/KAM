"""All-head ablations during training, using fixed development temperatures."""
import numpy as np
import torch as t
from headmatch import suppress,metrics,forward

@t.no_grad()
def intervention(m,probe,panel,beta,base):
    w,a=panel
    results=[]
    for x,b in zip(w.split(32),a.split(32)):
        clean=forward(m,probe,x,b)[1]
        per=[metrics(clean,x,beta)]
        for layer in (0,1):
            for head in range(3):
                edited=suppress(m,probe,x,b,layer,head)
                assert t.equal(edited[:,:3],clean[:,:3])
                per.append(metrics(edited,x,beta))
            assert t.equal(clean,forward(m,probe,x,b)[1])
        results.append(t.stack(per).cpu().numpy())
    v=np.concatenate(results,axis=1)
    np.testing.assert_allclose(v[0],base[:,[1,3]],rtol=0,atol=1e-10)
    assert np.isfinite(v).all()
    return v[1:].reshape(2,3,len(w),2)
