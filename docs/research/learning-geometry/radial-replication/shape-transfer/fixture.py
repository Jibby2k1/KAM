"""Check reciprocal swaps against direct module hooks and causality on synthetic inputs."""
import torch as t
from train import make
from calibration import forward
from masks import masks
from residual import install
from align import maps,procrustes
from patch import interventions, suffix, metrics


@t.no_grad()
def check(width, arch):
    x=t.randint(2046,(2,151))
    flags=t.randint(2,(2046,2)).bool()
    models=[]
    for rule in ('cc','cs'):
        m=make(width,arch,50111,'cpu').double()
        m.flag=t.nn.Parameter(t.randn(width,dtype=t.double))
        install(m,rule)
        for b in m.body[:2]:
            b.patch='clamp'
            b.scale.copy_(t.tensor([-.6,.2,-.08]))
        probe=t.nn.Linear(width,1).double()
        models.append((m,probe))
    models[1][0].body[0].out.weight.add_(t.randn(width,width)*.02)
    models[1][0].flag.mul_(.5)
    q=tuple(t.linalg.qr(t.randn(width,width,dtype=t.double)).Q for _ in range(2))
    def outputs(w):
        a=masks(w[:,:-1],flags)
        states=[forward(m,p,w,a)[0] for m,p in models]
        result=[]
        for i,(m,p) in enumerate(models):
            own,donor=states[i],states[1-i]
            variants=interventions(own,donor,i,q)
            for k,h in enumerate(variants):
                if k>=2:
                    r=q[k-2]
                    expected=t.einsum('btd,de->bte',donor,r if i==1 else r.T)
                    t.testing.assert_close(h,expected)
                    t.testing.assert_close(h.norm(dim=-1),donor.norm(dim=-1))
                elif k==1:assert t.equal(h,donor)
                else:assert t.equal(h,own)
                z=suffix(m,p,h,a)
                handle=m.body[0].register_forward_hook(lambda module,args,out:h)
                try:assert t.equal(z,forward(m,p,w,a)[1])
                finally:handle.remove()
                result.append(z)
            assert t.equal(result[-4],forward(m,p,w,a)[1])
            assert not t.equal(result[-4],result[-3])
        return t.stack(result)
    z=outputs(x)
    y=x.clone()
    y[:,77:]=(y[:,77:]+1)%2046
    assert t.equal(z[:,:,:77],outputs(y)[:,:,:77])


if __name__=='__main__':
    t.set_num_threads(1)
    t.manual_seed(46111)
    x=t.randn(28,15,9,dtype=t.double)+.25
    reflect=t.eye(9,dtype=t.double)
    reflect[:,[0,1]]=reflect[:,[1,0]]
    y=x@reflect
    q,d=maps(x,y,14)
    t.testing.assert_close(q[0],reflect,rtol=0,atol=1e-12)
    assert d['geometry'][1].max()<1e-24 and d['geometry'][2].mean()>.1
    assert all(i!=v for i,v in enumerate(d['permutation']))
    xt=x.clone();xt[14:]+=t.randn_like(xt[14:])
    changed,_=maps(xt,y,14)
    for a,b in zip(q,changed):assert t.equal(a,b)
    try:procrustes(t.zeros_like(x[0]),y[0])
    except AssertionError:pass
    else:raise AssertionError('rank gate failed')
    for width in [192,384]:
        for arch in ['dot','radial']:
            check(width,arch)
    tie=metrics(t.zeros((1,1,4)),t.tensor([[2]]),1.3)
    t.testing.assert_close(tie,t.tensor([[4.,3.]],dtype=t.double).log())
    print('Passed both directions, both widths and scorers, prefix causality, independent hook, orthogonal sham, exact restoration and rank tie checks.')

from patch import evaluate,conjugate,nll

@t.no_grad()
def finite_check(width,arch):
    m=make(width,arch,50111,'cpu').double()
    m.flag=t.nn.Parameter(t.randn(width,dtype=t.double))
    p=t.nn.Linear(width,1).double()
    install(m,'cs')
    for b in m.body[:2]:
        b.patch='clamp'
        b.scale.copy_(t.tensor([-.65,.31,-.18]))
    donor=t.randn(3,12,width,dtype=t.double)
    a=t.rand(3,12)>.5
    y=t.randint(2046,(3,12))
    beta=1.15
    q=t.linalg.qr(t.randn(width,width,dtype=t.double)).Q
    c,ids,s=conjugate(q)
    P=t.eye(width,dtype=t.double)[ids]*t.tensor(s)[:,None]
    t.testing.assert_close(c,P@q@P.T,rtol=0,atol=1e-14)
    t.testing.assert_close(t.linalg.eigvals(c).real.sort().values,t.linalg.eigvals(q).real.sort().values)
    for r in (q,c,q.T,c.T,t.eye(width,dtype=t.double)):
        end=donor@r
        curve,der,mse,err=evaluate(m,p,donor,end,a,beta,y,True)
        def f(step):
            return nll(m,p,donor+step*(end-donor),a,beta,y).mean(-1)
        eps=1e-5
        t.testing.assert_close(der,(f(eps)-f(-eps))/(2*eps),rtol=1e-6,atol=1e-8)
        t.testing.assert_close(curve,t.stack([f(k) for k in (0.,1.,.5,-1.)]))
        if t.equal(end,donor):
            assert not mse.any() and not der.any() and t.equal(curve[0],curve[1])

if __name__=='__main__':
    for d in (192,384):
        for arm in ('dot','radial'):finite_check(d,arm)
    print('Matched centered differences, forward and reverse AD, exact identity, signed conjugation and rotation spectra.')
