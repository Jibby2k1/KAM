"""No archives. Exact small synthetic laws, label permutation and torch Adam replay."""
import json
import numpy as np
from scipy.special import expit, logit
import torch
import optim


def fixture(n, offset, width=11, edges=False):
    rng = np.random.default_rng(1043+offset)
    S = rng.random((n, width)) > .55
    S[:, 0], S[:, 1] = True, False
    if edges:
        S[0], S[1], S[2, 1:] = False, True, False
    valid = S.any(1) & (~S).any(1)
    def norm(x):
        mass = x.sum(1, keepdims=True)
        return x/np.where(mass>0, mass, 1.)
    p = norm(rng.lognormal(size=S.shape))
    h = norm(S*rng.lognormal(size=S.shape))
    if edges:
        h[3] = norm((p[3]*S[3])[None,:])[0]
        p[4,S[4]] *= 1e-8
        p[4] /= p[4].sum()
    k = norm(p*~S)
    copy = norm(S*rng.lognormal(size=S.shape))
    a = .19*rng.beta(2., 3., n)*S.any(1)
    if edges:
        a[5] = 1e-10
    b = (p*S).sum(1)
    stock = (1-a[:,None])*p + a[:,None]*copy
    s = (stock*S).sum(1)
    x = rng.normal(size=(n, 6))
    x[:, 0] = logit(np.where(valid,b,.5))
    z = logit(np.where(valid,s,.5))
    y = rng.integers(width, size=n)
    def tape(y):
        i = np.arange(n)
        return dict(x=x, z=z, a0=a, b=b, s=s, p=p[i,y], h=h[i,y], k=k[i,y],
            stock=stock[i,y], copy=copy[i,y], valid=valid, hit=S[i,y],
            host=np.arange(n)%16+offset, pin=p[S], hin=h[S],
            rowptr=np.r_[0,S.sum(axis=1).cumsum()].astype(np.int64))
    return tape(y), tape((y+1)%width), p, h, S


def dense():
    a, alt, p, h, S = fixture(300, 40, edges=True)
    r, stats = optim.dataset(a)
    optim.check_csr(a,r)
    idx = np.where(r["valid"])[0][::-1]
    B = optim.Batch(r, a, idx)
    beta = np.linspace(-.1, .1, 14)
    grad, score, t, g, c = B.update_inputs(beta)
    ray = optim.Ray(B,t,g,c)
    other = optim.Batch(optim.dataset(alt,stats)[0], alt, idx)
    _, s2, *rest = other.update_inputs(beta)
    assert not np.allclose(score,s2)
    ray2 = optim.Ray(other, *rest)
    for k in ray.fi:
        np.testing.assert_array_equal(ray.fi[k], ray2.fi[k])
    p, h, S = p[idx], h[idx], S[idx]
    q = c[:,None]*p + g[:,None]*h
    post = g[:,None]*h/q
    m = (q*S).sum(1)
    close = lambda a,b: np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    close(q.sum(1), 1.)
    close(ray.fi["token"], (q*(post-g[:,None])**2).sum(1))
    close(ray.fi["event"], g*g*(1-m)/m)
    close(ray.fi["complete"], g*c)
    cond = q*S/m[:,None]
    gap = g*g/m * ((h-cond)**2/np.where(S,cond,1.)).sum(1)
    close(gap,ray.fi["token"]-ray.fi["event"])
    close(gap[np.isin(idx,[2,3])],0.)
    shift = B.X @ grad
    for eta in (.001, 1., 4.):
        new = expit(t+eta*shift)
        qq = new[:,None]*h+(1-new[:,None])*p
        D = (q*np.log(q/qq)).sum(1).mean()
        cost, slope = ray.cost(shift, eta)
        close(D, cost)
        close(slope,-(q*(h-p)/qq).sum(1) @ (shift*new*(1-new))/len(idx))
    eta, _ = ray.match(shift)
    close(ray.direct(shift,eta), optim.TARGET)
    for i in [0,1]:
        close(optim.forecast(r,beta)[0][i],-np.log(a["stock"][i]))


def run():
    torch.set_num_threads(1)
    dense()
    f = fixture(4096, 0)[0]
    c = fixture(900, 80)[0]
    d = fixture(512, 180)[0]
    state = optim.train(f,c)
    frozen = json.loads(json.dumps(state,allow_nan=False))
    scores, _ = optim.evaluate(d,frozen)
    assert scores["128"]["losses"]["tuned"] == scores["128"]["losses"][frozen["selected"]]
    # Independent torch.autograd gradient and torch.optim.Adam updates from unmodified rates.
    r, _ = optim.dataset(f)
    batch_order = np.random.default_rng(731940).permutation(np.flatnonzero(f["valid"]))
    X, z, p, h = [torch.tensor(r[k]) for k in ("X", "offset", "p", "h")]
    worst = 0.
    for name, lr in optim.RATES.items():
        w = torch.zeros(14, dtype=torch.float64, requires_grad=True)
        ref = torch.optim.Adam([w], lr=lr, betas=(.9,.999), eps=1e-8)
        for j, idx in enumerate(np.array_split(batch_order,128),1):
            ref.zero_grad()
            a = torch.sigmoid(z[idx] + X[idx] @ w)
            loss = -((1-a)*p[idx]+a*h[idx]).log().mean()
            loss.backward()
            ref.step()
            if j in optim.AGES:
                want = frozen["checkpoints"][str(j)][name]["beta"]
                worst = max(worst,float(abs(w.detach().numpy()-want).max()))
    assert worst < 1e-10, worst
    kl_error = max(step["arms"][arm]["residual"] for step in frozen["trace"] for arm in optim.MATCHED)
    print("Dense law, KL, derivative, Fisher, support, relabeling and Adam passed.",
          "max Adam drift", worst, "max KL relative error", kl_error)


if __name__ == "__main__":
    run()
