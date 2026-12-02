"""Independent exact verification plus bounded floating candidate search."""
from math import gcd

import numpy as np

TOL=1e-8
TIME_LIMIT=3.
SCALES=(2**10,2**20,2**30,2**40)
SUPPORT=(1e-7,1e-9,1e-11,0.)
METHOD="highs-ds"


def require(ok,description):
    if not ok:
        raise ValueError(description)


def dots(X, w):
    return np.asarray(X,dtype=object)@np.asarray(w,dtype=object)


def verify_certificate(X,h,receipt):
    kind=receipt["classification"]
    if kind=="forced":
        ids=receipt["training_row_indices"]
        values=receipt["numerators"]
        den=receipt["common_denominator"]
        require(type(den) is int and den>0 and len(ids)==len(values)>0 and len(set(ids))==len(ids)
                and all(type(k) is int and 0<=k<len(X) for k in ids)
                and all(type(v) is int and v>0 for v in values),"invalid exact cone certificate")
        require(np.array_equal(dots(X[ids].T,values),den*h.astype(object)),"cone equations failed exactly")
        return
    if kind=="reversible":
        w=receipt["weight_integer_numerators"]
        den=receipt["common_denominator"]
        require(len(w)==X.shape[1] and all(type(x) is int for x in w) and type(den) is int and den>0,
                "invalid exact reversal certificate")
        train=dots(X,w)
        held=int(dots(h,w))
        require(min(train)>0 and held<0 and int(min(train))==receipt["train_min_integer_margin"]
                and held==receipt["oriented_held_integer_margin"],"strict reversal margins failed exactly")
        return
    require(kind=="unresolved","unknown certificate classification")


def transport(certificate,sign):
    b=dict(certificate)
    if b["classification"]=="reversible":
        b["weight_integer_numerators"]=[
            int(s)*w for s,w in zip(sign,b["weight_integer_numerators"],strict=True)]
    return b


def solve_lp(*args,**kwargs):
    import warnings

    from scipy.optimize import OptimizeWarning,linprog
    options={"time_limit":TIME_LIMIT,"primal_feasibility_tolerance":TOL,
             "dual_feasibility_tolerance":TOL,"threads":1,"parallel":False}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*",
                                category=OptimizeWarning)
        return linprog(*args,method=METHOD,options=options,**kwargs)


def reversal_candidate(X,h):
    from scipy.sparse import csr_matrix,eye,hstack,vstack

    d=X.shape[1]
    cols=csr_matrix((len(X)+1,1))
    head=hstack((csr_matrix(np.vstack((-X,h))),cols),format="csr")
    I=eye(d,format="csr")
    less=-csr_matrix(np.ones((d,1)))
    A=vstack((head,hstack((I,less)),hstack((-I,less))),format="csr")
    b=np.r_[np.full(len(X)+1,-1.,dtype=np.float64),np.zeros(2*d)]
    objective=np.r_[np.zeros(d),1.]
    raw=solve_lp(objective,A_ub=A,b_ub=b,bounds=[(None,None)]*d+[(0,None)])
    record={"status":int(raw.status),"solver_returned_candidate":raw.x is not None,
            "LP_iterations":int(raw.nit or 0),"candidate_scales_attempted":[]}
    if raw.x is None or not np.isfinite(raw.x).all():
        return None,record
    for scale in SCALES:
        record["candidate_scales_attempted"].append(scale)
        candidate=[round(float(x)*scale) for x in raw.x[:d]]
        whole,den=reduce_fraction(candidate,scale)
        train=dots(X,whole)
        held=int(dots(h,whole))
        if min(train)>0 and held<0:
            evidence={"classification":"reversible","weight_integer_numerators":whole,"common_denominator":den,
                      "train_min_integer_margin":int(min(train)),"oriented_held_integer_margin":held}
            verify_certificate(X,h,evidence)
            return evidence,record
    return None,record


def reduce_fraction(values,den):
    # Normalizing the common exact denominator preserves the mathematical vector.
    signature=gcd(*values,den)
    if den<0:
        signature=-signature
    return [int(v)//signature for v in values],int(den)//signature


def recover_cone_atoms(X,h,ids):
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix
    from sympy.polys.matrices.exceptions import DMNonInvertibleMatrixError,DMShapeError

    if not ids or len(ids)>X.shape[1]:
        return None
    A=DomainMatrix.from_list(X[ids].T.tolist(),ZZ)
    b=DomainMatrix.from_list(h[:,None].tolist(),ZZ)
    try:
        q,den=A.solve_den(b,method="rref")
    except (DMNonInvertibleMatrixError,DMShapeError,ZeroDivisionError):
        return None
    if den==0 or q.shape!=(len(ids),1):
        return None
    raw,divisor=reduce_fraction([int(v[0]) for v in q.to_list()],int(den))
    if any(v<0 for v in raw) or not any(raw):
        return None
    filtered=[(i,v) for i,v in zip(ids,raw,strict=True) if v>0]
    evidence={"classification":"forced","training_row_indices":[i for i,_ in filtered],
              "numerators":[v for _,v in filtered],"common_denominator":divisor}
    if not np.array_equal(dots(X[evidence["training_row_indices"]].T,evidence["numerators"]),
                          divisor*h.astype(object)):
        return None
    verify_certificate(X,h,evidence)
    return evidence


def cone_candidate(X,h):
    from scipy.sparse import csr_matrix

    raw=solve_lp(np.ones(len(X)),A_eq=csr_matrix(X.T),b_eq=h,bounds=(0,None))
    meta={"status":int(raw.status),"solver_returned_candidate":raw.x is not None,
          "LP_iterations":int(raw.nit or 0),"exact_support_attempts":[]}
    if raw.x is None or not np.isfinite(raw.x).all():
        return None,meta
    seen=set()
    for threshold in SUPPORT:
        ids=tuple(map(int,np.flatnonzero(raw.x>threshold)))
        if ids in seen:
            continue
        seen.add(ids)
        meta["exact_support_attempts"].append({"threshold":threshold,"support_size":len(ids)})
        result=recover_cone_atoms(X,h,list(ids))
        if result is not None:
            return result,meta
    return None,meta


def propose(X,h):
    found,rev=reversal_candidate(X,h)
    if found is not None:
        return found,{"reversal":rev,"cone":None}
    found,cone=cone_candidate(X,h)
    return (found if found is not None else {"classification":"unresolved"}),{"reversal":rev,"cone":cone}


def hand_fixture(use_solver=False):
    X=np.array([[2,0],[0,3],[4,6]],dtype=np.int64)
    forced=np.array([1,1],dtype=np.int64)
    reversed=np.array([1,-1],dtype=np.int64)
    zero=np.zeros(2,dtype=np.int64)
    ref={"classification":"forced","training_row_indices":[0,1],"numerators":[3,2],"common_denominator":6}
    neg={"classification":"reversible","weight_integer_numerators":[1,2],"common_denominator":1,
          "train_min_integer_margin":2,"oriented_held_integer_margin":-1}
    verify_certificate(X,forced,ref)
    verify_certificate(X,reversed,neg)
    verify_certificate(X,zero,{"classification":"unresolved"})
    for receipt,h in (({**ref,"numerators":[3,3]},forced),({**neg,"weight_integer_numerators":[1,-1]},reversed)):
        try:
            verify_certificate(X,h,receipt)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a deliberately invalid exact certificate")
    if use_solver:
        for h,want in ((forced,"forced"),(reversed,"reversible"),(zero,"unresolved")):
            proposal,_=propose(X,h)
            verify_certificate(X,h,proposal)
            require(proposal["classification"]==want,"known bounded LP smoke classification mismatch")
    return {"hand_forced_fractional":True,"hand_strict_reversal":True,"hand_unresolved_zero":True,
            "deliberately_invalid_rejected":True,"bounded_LP_smoke":bool(use_solver)}
