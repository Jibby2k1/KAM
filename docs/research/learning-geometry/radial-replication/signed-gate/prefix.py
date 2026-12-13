import numpy as np
import torch as t
from calibration import forward
from masks import masks

positions=tuple(range(9,150,20))

def donors(n,h):
    out=[]
    for seed in (49511,49512):
        rng=np.random.Generator(np.random.PCG64([seed,h]))
        while True:
            p=rng.permutation(n)
            if (p!=np.arange(n)).all():break
        assert np.array_equal(np.sort(p),np.arange(n))
        out.append(p)
    assert not np.array_equal(*out)
    return np.stack(out)

@t.no_grad()
def test(models,panels,flags):
    tables=[]
    changes=[]
    for h,(w,a) in enumerate(panels):
        pair=t.as_tensor(donors(len(w),h),device=w.device)
        docs=t.stack([w,w[pair[0]],w[pair[1]]])
        assert t.equal(masks(w[:,:-1],flags),a)
        ids=t.arange(2046,device=w.device)
        batches=[]
        for group in docs.split(32,dim=1):
            x=group[0]
            def logits(m,p,u):
                return forward(m,p,u,masks(u[:,:-1],flags))[1]
            ref=[logits(m,p,x) for m,p,b in models]
            rows=[]
            for i in positions:
                cut=i-8
                assert cut>=1
                cond=[]
                for j in range(3):
                    u=t.cat([group[j,:,:cut],x[:,cut:]],dim=1)
                    assert t.equal(u[:,cut:],x[:,cut:])
                    if not j:assert t.equal(u,x)
                    y=x[:,i+1,None]
                    scores=[]
                    dif=[]
                    for k,(m,p,b) in enumerate(models):
                        v=logits(m,p,u)[:,i]
                        orig=ref[k][:,i]
                        if k>=2 or not j:assert t.equal(v,orig)
                        dif.append((v-orig).abs().max())
                        q=v.double()*b
                        truth=q.gather(1,y)
                        rank=1+((q>truth)|((q==truth)&(ids<y))).sum(1)
                        loss=q.logsumexp(1)-truth[:,0]
                        scores.append(t.stack([loss,rank.double().log(),(rank==1).double()],1))
                    changes.append(t.stack(dif))
                    cond.append(t.stack(scores))
                rows.append(t.stack(cond,1))
            batches.append(t.stack(rows,3))
        tables.append(t.cat(batches,2))
    a=t.stack(changes).amax(0)
    assert t.isfinite(a).all() and (a[2:]==0).all()
    return dict(scores=t.cat(tables,2).cpu().numpy(),peak=a.cpu().numpy())
