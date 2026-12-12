"""Compare the closed-form distance with an independent linear program.

Requires NumPy and SciPy. No external data, model or GPU.
"""
import numpy as np
from scipy.optimize import linprog


def distance(p, q, s, alpha):
    f = (1-alpha)*p
    oversupply = np.maximum(f-q,0).sum()
    outside = np.maximum(q[~s]-f[~s],0).sum()
    return max(oversupply, outside)


def solve(p, q, s, alpha):
    # Variables are the memory law on S, followed by per-token absolute errors.
    n = len(p)
    m = int(s.sum())
    mem = np.eye(n)[:,s]
    residual = q-(1-alpha)*p
    ans = linprog(np.r_[np.zeros(m),np.full(n,.5)],
                  A_ub=np.block([[alpha*mem,-np.eye(n)],[-alpha*mem,-np.eye(n)]]),
                  b_ub=np.r_[residual,-residual],
                  A_eq=np.r_[np.ones(m),np.zeros(n)][None,:],b_eq=[1.0],
                  bounds=(0,None),method="highs")
    assert ans.success, ans.message
    return ans.fun


def global_distance(p,q,s):
    """At fixed retained decoder share z one term increases and one decreases."""
    lo,hi=0.,1.
    for _ in range(70):
        z=(lo+hi)/2
        if np.maximum(z*p-q,0).sum() < np.maximum(q[~s]-z*p[~s],0).sum():
            lo=z
        else:
            hi=z
    return distance(p,q,s,1-hi)


def global_lp(p,q,s):
    # All mixtures form the convex hull of p and the memory simplex.
    n=len(p)
    vertices=np.column_stack((p,np.eye(n)[:,s]))
    m=vertices.shape[1]
    ans=linprog(np.r_[np.zeros(m),np.full(n,.5)],
                A_ub=np.block([[vertices,-np.eye(n)],[-vertices,-np.eye(n)]]),
                b_ub=np.r_[q,-q],A_eq=np.r_[np.ones(m),np.zeros(n)][None,:],
                b_eq=[1.],bounds=(0,None),method="highs")
    assert ans.success, ans.message
    return ans.fun


def validate():
    rng = np.random.default_rng(91371)
    errors, free = [], []
    cases = [(np.array([.3,.2,.5]),np.array([.585,.065,.35]),np.array([1,1,0],bool),.30)]
    for width in (3,6,11):
        for _ in range(28):
            s = np.zeros(width,bool)
            s[rng.choice(width,size=rng.integers(1,width),replace=False)]=True
            p,q = rng.dirichlet(np.ones(width),size=2)
            for a in (0.,1.,rng.uniform()):
                cases.append((p,q,s,a))
            a = rng.uniform()
            n = p[s].sum() + a*(1-p[s].sum())
            v = (1-a)*p
            v[s] = n*rng.dirichlet(np.ones(int(s.sum())))
            cases.append((p,v,s,a))
            # Matching outside probabilities reduce the formula to a deficit on S.
            mismatch = np.maximum((1-a)*p[s]-v[s],0).sum()
            assert abs(distance(p,v,s,a)-mismatch)<1e-12
    for p,q,s,alpha in cases:
        assert abs(p.sum()-1)<1e-12 and abs(q.sum()-1)<1e-12
        errors.append(abs(solve(p,q,s,alpha)-distance(p,q,s,alpha)))
        optimum=global_distance(p,q,s)
        assert optimum<=distance(p,q,s,alpha)+1e-12
        free.append(abs(global_lp(p,q,s)-optimum))
    assert max(errors+free)<1e-8
    assert abs(global_distance(*cases[0][:3])-3/56)<1e-12
    print(f"{len(free)} free-weight LP checks, maximum discrepancy {max(free):.3g}, example TV 3/56")
    assert abs(distance(*cases[0])-.075)<1e-12
    print(f"{len(cases)} LP checks, maximum discrepancy {max(errors):.3g}, example TV 0.075")


if __name__ == "__main__":
    validate()
