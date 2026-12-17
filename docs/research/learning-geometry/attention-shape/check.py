"""CPU-only deterministic derivative tests. No model files, data, or network."""
import json, math
from collections import defaultdict
import torch as T
import torch.nn.functional as F

T.set_default_dtype(T.float64)
T.set_num_threads(1)
T.manual_seed(140053)
eps = 2e-11
errors = defaultdict(float)


def near(k, a, b):
    e = (T.as_tensor(a)-T.as_tensor(b)).abs().max().item()
    if not e < eps:
        raise ArithmeticError((k,e))
    errors[k] = max(errors[k],e)


def geometry(z, v):
    p = z.softmax(0)
    mean = lambda a: p @ a
    ip = lambda a,b: mean(a*b)
    size = lambda a: ip(a,a).sqrt()
    unit = lambda a: a/size(a) if size(a) > 1e-13 else T.zeros_like(a)
    center = lambda a: a-mean(a) if a.min()!=a.max() else T.zeros_like(a)
    axis = unit(center(z))
    neutral = lambda a: center(a)-ip(a,axis)*axis
    g = neutral(center(z).relu())
    r = neutral(v)
    return p,ip,size,unit,center,axis,unit(g),r


def dx(fun):
    t = T.tensor(0.,requires_grad=True)
    return T.autograd.grad(fun(t),t)[0].detach()


def check(z,objective):
    pp=z.softmax(0).requires_grad_()
    u=T.autograd.grad(objective(pp),pp)[0].detach()
    p,ip,size,unit,center,axis,line,r = geometry(z,u)
    best = unit(r)
    best_gain = size(r)
    hinge_gain = ip(u,line)
    c, b, m = ip(u,axis)**2, hinge_gain**2, size(r-hinge_gain*line)**2
    near('split',size(center(u))**2,c+b+m)
    near('unit',size(best),float(best_gain>1e-13))
    near('zero_mean',p@r,0.)
    near('neutral',ip(z,best),0.)
    # Independent null-space solution in whitened coordinates.
    V=T.stack([p.sqrt(),p.sqrt()*z])
    _,sing,W=T.linalg.svd(V,full_matrices=True)
    basis=W[(sing>1e-12).sum().item():].T
    projected=basis@(basis.T@(u*p.sqrt()))
    near('svd_vector',projected,p.sqrt()*r)
    near('svd_bound',projected.norm(),best_gain)
    scores=z.detach().requires_grad_()
    logit_gradient=T.autograd.grad(objective(scores.softmax(0)),scores)[0]
    near('pullback',logit_gradient,p*center(u))
    near('dual_energy',(logit_gradient**2/p).sum(),c+b+m)
    for f,gain in [(best,best_gain),(line,hinge_gain),(-line,-hinge_gain)]:
        row=lambda t:(z+t*f).softmax(0)
        near('target_dx',dx(lambda t:objective(row(t))),gain)
        near('entropy_dx',dx(lambda t:-(row(t)@row(t).log())),0.)
        if best_gain>1e-13:
            near('regret',best_gain-gain,best_gain/2*(1-size(f)**2+size(f-best)**2))
    return dict(total=float(c+b+m),entropy_axis=float(c),hinge=float(b),missed=float(m),
                best_slope=float(best_gain),signed_hinge_slope=float(hinge_gain),
                captured_fraction=float(b/(b+m)) if b+m>1e-20 else None)


def witness(label,weights,utility):
    z=T.tensor(weights,dtype=T.float64).log()
    u=T.as_tensor(utility,dtype=T.float64)
    p=z.softmax(0)
    score=lambda q:F.logsigmoid(2*((q-p)@u))
    r=check(z,score)
    return dict(label=label,weights=weights,utility=u.tolist(),**r)


def examples():
    d=[1.,-1.,.25,0.]
    w=[1,2,4,8]
    z=T.tensor(w,dtype=T.float64).log()
    _,_,_,unit,_,x,g,r=geometry(z,T.tensor(d))
    cases=[
        witness('Single key',[1],[2]),
        witness('Uniform',[1,1,1],[1,-1,0]),
        witness('Affine',w,z),
        witness('Two distinct',[1,2],[1,-1]),
        witness('Three distinct',[1,2,4],[1,-1,.25]),
        witness('Four distinct',w,d),
        witness('Tied contrast',[1,1,2,4],[1,-1,0,0]),
        witness('Constructed mixture',w,.5*x+.5*g+unit(r)/math.sqrt(2)),
    ]
    for i in (0,2,3):near('null',cases[i]['best_slope'],0.)
    near('interpolation',cases[4]['captured_fraction'],1.)
    near('four_key_exact',cases[5]['best_slope'],math.sqrt(13/60))
    for i in (1,5,6):near('invisible',cases[i]['captured_fraction'],0.)
    near('mixture',[cases[7][k] for k in ('entropy_axis','hinge','missed')],[.25,.25,.50])
    return cases


if __name__=='__main__':
    cases=examples()
    n=0
    for length in [1,2,3,4,8,16]:
        for repeat in range(12):
            z=T.randn(length)
            A=T.randn(length,5)
            B=T.randn(5,7)
            b=T.randn(5)
            C=T.randn(7,4)
            def objective(p):
                return ((((p@A+b).tanh()@B).sin())@C).log_softmax(0)[1]
            check(z,objective)
            n+=1
    print(json.dumps(dict(dtype=str(T.get_default_dtype()), torch=T.__version__,seed=140053,
                          atol=eps,random_nonlinear_rows=n,examples=cases,max_abs_errors=errors),
                     indent=2,allow_nan=False))
