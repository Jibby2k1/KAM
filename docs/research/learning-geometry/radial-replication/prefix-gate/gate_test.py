"""Synthetic CPU checks only. Run python -B gate_test.py."""
import numpy as np
import torch as t
import gate


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def derivatives():
    rng = np.random.default_rng(70910)
    A = rng.normal(size=(199,4))
    A[:,0] = 1.
    n,c = -rng.exponential(size=(2,len(A)))
    b = rng.normal(size=4)
    v,g,H = gate._objective(b,A,n,c)
    def direct(x):
        z = t.as_tensor(A) @ x
        p = t.sigmoid(z)
        return -(p*t.tensor(n).exp() + (1-p)*t.tensor(c).exp()).log().mean() + .0005*x.square().sum()
    x = t.tensor(b, requires_grad=True)
    np.testing.assert_allclose(v,direct(x).item(),atol=1e-13,rtol=0)
    np.testing.assert_allclose(g,t.autograd.functional.jacobian(direct,x).numpy(),atol=1e-13,rtol=0)
    np.testing.assert_allclose(H,t.autograd.functional.hessian(direct,x).numpy(),atol=1e-13,rtol=0)


def visible():
    # Two causal, fixed lookup predictors. Alter labels and every later token.
    stream = t.randint(37,(64,16))
    net,tab = [t.randn(37,37,dtype=t.double).log_softmax(-1) for _ in range(2)]
    def produce(w):
        n,c = net[w[:,:-1]],tab[w[:,:-1]]
        return n,c,gate.features(n,c)
    n,c,X = produce(stream)
    def target(u):
        return u.gather(-1,stream[:,1:,None]).squeeze(-1)
    m = gate.fit(X,target(n),target(c))
    assert m.dtype == np.float64 and m.shape == (10,)
    copied = m.copy()
    sham = gate.fit(gate.shift(X),target(n),target(c))
    assert t.equal(gate.shift(X),t.cat([gate.shift(b) for b in X.split(32)]))
    np.testing.assert_array_equal(gate.shift(X).numpy(),gate.shift(X.numpy()))
    for i in range(64):
        assert t.equal(gate.shift(X)[i],X[32*(i//32)+(i-1)%32])
    for cut in (1,5,11,15):
        changed = stream.clone()
        changed[:,cut:] = (changed[:,cut:]+11)%37
        a,b,Y = produce(changed)
        assert t.equal(X[:,:cut],Y[:,:cut])
        for par in (m,sham):
            assert t.equal(gate.weight(X,par)[:,:cut],gate.weight(Y,par)[:,:cut])
            assert t.equal(gate.logmix(n,c,X,par)[:,:cut],gate.logmix(a,b,Y,par)[:,:cut])
    np.testing.assert_array_equal(copied,m)
    p,q = n.exp(),c.exp()
    mixture = .5*(p+q)
    Hn,Hc,js = X.unbind(-1)
    assert t.allclose(Hn,-(p*n).sum(-1))
    assert t.allclose(Hc,-(q*c).sum(-1))
    assert t.allclose(js,.5*(p*(n-mixture.log())+q*(c-mixture.log())).sum(-1))
    alpha = gate.weight(X,m)[...,None]
    assert t.allclose(gate.logmix(n,c,X,m).exp(),alpha*p+(1-alpha)*q,atol=1e-14,rtol=0)
    cached = t.cat([gate.features(k,l) for k,l in zip(n.split(7),c.split(7))])
    assert t.equal(cached,X)
    np.testing.assert_array_equal(gate.fit(cached,target(n),target(c)),m)
    rejects(lambda:gate.features(n+1,c))
    rejects(lambda:gate.fit(X,target(n),target(c)[:,:4]))
    rejects(lambda:gate.logmix(n,c,X[:1],m))
    rejects(lambda:gate.shift(X[:33]))


def stability():
    # Balanced label signal from a prefix flag. Alternation across windows
    # allows the shifted refit to invert it, so this also checks sign symmetry.
    n = t.tensor([[.99,.01],[.51,.49]],dtype=t.double).log().repeat(16,1)[:,None]
    c = n.roll(1,0)
    X = gate.features(n,c)
    m = gate.fit(X,n[...,0],c[...,0])
    w = gate.weight(X,m)
    assert (w[::2]>.95).all() and (w[1::2]<.05).all()
    y = gate.fit(gate.shift(X),n[...,0],c[...,0])
    np.testing.assert_allclose(gate.weight(X,y),1-w,atol=1e-12,rtol=0)
    extremely = t.tensor([[0.,-20000.],[-20000.,0.]],dtype=t.double)
    opposite = extremely.flip(-1)
    Z = gate.features(extremely,opposite)
    assert t.isfinite(Z).all()
    assert t.allclose(Z[:,2],t.full((2,),np.log(2),dtype=t.double))
    for logit in (0.,1000.,-1000.):
        params = np.r_[np.zeros(3),np.ones(3),logit,np.zeros(3)]
        out = gate.logmix(extremely,opposite,Z,params)
        assert t.isfinite(out).all() and out.logsumexp(-1).abs().max()<1e-12
        assert abs(out[0,0]-out[0,1]-logit)<1e-10
    const = np.zeros((50,3))
    tie = gate.fit(const,np.zeros(50),np.zeros(50))
    np.testing.assert_array_equal(tie[6:],0)
    for sign in (-1,1):
        q = np.full(50,-20000.)
        a,b = (q,np.zeros(50)) if sign<0 else (np.zeros(50),q)
        m = gate.fit(const,a,b)
        assert np.isfinite(m).all() and m[6]*sign>4.
        assert np.all(m[7:]==0)
    rejects(lambda:gate.fit(const,a,np.full(50,np.nan)))


if __name__=='__main__':
    t.set_num_threads(1)
    t.manual_seed(38008)
    derivatives()
    visible()
    stability()
    print('Passed independent objective, gradient and Hessian checks, causal suffix perturbations, block shifts, chunk caching, degenerate and extreme cases.')
