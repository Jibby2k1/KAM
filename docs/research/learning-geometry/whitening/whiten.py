"""Fixed-budget learning on a linear categorical retrieval law."""
from pathlib import Path
import hashlib
import json
import sys

import torch as T

T.set_num_threads(1)
T.set_default_dtype(T.float64)
T.use_deterministic_algorithms(True)
SEEDS=tuple(range(4941,4957))
GEOM=("mixed","aligned","equal")
PRE=("raw","diagonal","full")
METHODS=("adam","gradient","fisher")
FIELDS=("loss","drop","batch","held","norm","first","second","bound")
HERE=Path(__file__).resolve().parent


def kl(l,z):
    """Mean KL(old || new) over batch, separately for each trajectory."""
    return (l.exp()*(l-z)).sum(-1).mean(0)


def stats(X,l,y):
    p=l.exp()
    g=(X*(p-y).unsqueeze(-1)).sum(1).mean(0)
    c=X-(p.unsqueeze(-1)*X).sum(1,keepdim=True)
    F=c.flatten(0,1).T@(p.unsqueeze(-1)*c).flatten(0,1)/len(X)
    return g,F


def whitener(a,mode):
    """Fit only to unlabeled first-batch contexts. No subtraction of means."""
    C=a.T@a/len(a)
    e,U=T.linalg.eigh(C)
    assert e.min()>0
    P=(T.eye(a.size(1)),C.diag().rsqrt().diag(),(U*e.rsqrt())@U.T)[mode]
    D=P.T@C@P
    if mode==2:
        T.testing.assert_close(D,T.eye(len(D)),rtol=0,atol=1e-10)
    if mode:
        T.testing.assert_close(D.diag(),T.ones(len(D)),rtol=0,atol=1e-10)
    return P,dict(before=T.linalg.cond(C).item(),after=T.linalg.cond(D).item(),
                  error=(D-T.eye(len(D))).abs().max().item())


def features(a,k):
    return (a[:,None,:,None]*k[:,:,None,:]).flatten(2)


def scale(l,z,target):
    """Find positive multipliers for several directions simultaneously."""
    p=l.exp()
    variance=(p*(z-(p*z).sum(-1,True)).square()).sum(-1).mean(0)
    def cost(a):
        return kl(l,(l+a[None,:,None]*z).log_softmax(-1))
    hi=2*(2*target/variance).sqrt()
    for _ in range(12):
        under=cost(hi)<target
        if not under.any():
            break
        hi=T.where(under,hi*2,hi)
    else:
        raise RuntimeError("No finite upper bracket")
    lo=T.zeros_like(hi)
    for _ in range(35):
        mid=(lo+hi)*.5
        under=cost(mid)<target
        lo,hi=T.where(under,mid,lo),T.where(under,hi,mid)
    return (lo+hi)*.5


def adam(g,m,v,step):
    m=.9*m+.1*g
    v=.999*v+.001*g.square()
    a=-.015*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8)
    return a,m,v


def scores(X,w):
    return (X@w.T).transpose(1,2)


def run(seed,cell,device="cuda",tiny=False):
    """Single paired replicate. Latent data are generated independently of cell."""
    geom,mode=divmod(cell,3)
    d,K,B,N,steps=(3,4,40,80,5) if tiny else (8,12,1024,4096,64)
    rng=T.Generator(device="cpu").manual_seed(seed)
    def norm(*s):return T.randn(*s,generator=rng)
    digest=hashlib.sha256()
    def record(*items):
        for x in items:digest.update(x.contiguous().numpy().tobytes())
    W=norm(d,d)
    W=W/W.norm()
    R=T.linalg.qr(norm(d,d))[0]
    record(W,R)
    S=T.linspace(0.,-4.,d).exp2().diag()
    A=(S@R,S,R)[geom]
    def batch(n):
        x,k=norm(n,d),norm(n,K,d)
        law=((x@W)[:,None,:]*k).sum(-1).log_softmax(-1)
        record(x,k)
        return x@A,k,law
    test,k0,t=batch(N)
    a,k,train=batch(B)
    P,moment=whitener(a,mode)
    T.testing.assert_close((test@P)@T.linalg.solve(A@P,W),test@T.linalg.solve(A,W),
                           atol=1.e-11,rtol=0.)
    V=features(test@P,k0).to(device)
    t=t.to(device)
    q=T.zeros(d*d,device=device)
    w=T.zeros(3,d*d,device=device)
    eye=T.eye(d*d,device=device)
    m=v=ma=va=0
    prev=scores(V,w)
    last=prev.log_softmax(-1)
    base=kl(t,last[:,0])
    trace=[]
    targets=[]
    for step in range(1,steps+1):
        if step>1:a,k,train=batch(B)
        labels=T.multinomial(train.exp(),1,generator=rng).flatten()
        record(labels)
        y=T.nn.functional.one_hot(labels,K).double().to(device)
        X=features(a@P,k).to(device)
        raw=features(a,k).to(device)
        prior=(raw@q).log_softmax(-1)
        gr=(raw*(prior.exp()-y).unsqueeze(-1)).sum(1).mean(0)
        direction,ma,va=adam(gr,ma,va,step)
        q=q+direction
        target=kl(prior,(raw@q).log_softmax(-1))
        old=scores(X,w).log_softmax(-1)
        grad=[(X*(old[:,j].exp()-y).unsqueeze(-1)).sum(1).mean(0) for j in (0,1)]
        ga,m,v=adam(grad[0],m,v,step)
        g,F=stats(X,old[:,2],y)
        gf=-T.linalg.solve(F+eye*F.diag().mean()*.001,g)
        rays=T.stack((ga,-grad[1],gf))
        lengths=scale(old,scores(X,rays),target)
        update=rays*lengths[:,None]
        if mode==0:
            update[0]=direction
        w=w+update
        cost=kl(old,scores(X,w).log_softmax(-1))
        nxt=scores(V,w)
        now=nxt.log_softmax(-1)
        z=nxt-prev
        p=last.exp()
        first=((p-t.exp()[:,None,:])*z).sum(-1).mean(0)
        second=(p*(z-(p*z).sum(-1,True))**2).sum(-1).mean(0)
        bound=(z.amax(-1)-z.amin(-1)).pow(3).mean(0)/6
        loss=kl(t[:,None,:],now)
        delta=loss-kl(t[:,None,:],last)
        held=kl(last,now)
        trace.append(T.stack([loss,-delta,cost,held,update.norm(dim=1),first,second,bound],1))
        prev,last=nxt,now
        targets.append(target)
    budget=T.stack(targets).cpu()
    rec=T.stack(trace).cpu()
    loss,drop,cost,held,norms,first,second,bound=rec.unbind(2)
    assert T.isfinite(rec).all() and budget.min()>0 and cost.min()>0
    assert (cost-budget[:,None]).abs().max()<=1e-9
    assert (drop+first+held).abs().max()<=1e-10
    assert ((drop+first+second/2).abs()-bound).max()<=1e-10
    assert (loss[-1]+drop.sum(0)-base.cpu()).abs().max()<=1e-10
    return dict(seed=seed,initial=base.item(),data=digest.hexdigest(),moment=moment,
                budget=budget.tolist(),trace=rec.tolist())


def main(cell):
    assert __debug__ and cell in range(9) and T.cuda.is_available()
    rows=[]
    for seed in SEEDS:
        rows.append(run(seed,cell))
        print("seed",seed,"finished",flush=True)
    payload=dict(cell=cell,geometry=GEOM[cell//3],transform=PRE[cell%3],
                 seeds=SEEDS,arms=METHODS,fields=FIELDS,rows=rows,torch=T.__version__,
                 gpu=T.cuda.get_device_name(),inputs=hashlib.sha256((HERE/"INPUT.sha256").read_bytes()).hexdigest())
    with (HERE/f"CELL_{cell}.json").open("x") as f:
        json.dump(payload,f,allow_nan=False,separators=(",",":"))


if __name__=="__main__":
    main(int(sys.argv[1]))
