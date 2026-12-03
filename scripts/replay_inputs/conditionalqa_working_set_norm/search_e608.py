"""Bounded restricted-dual search and independent primal/dual norm certificates."""

from fractions import Fraction
from math import isfinite, lcm
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize


FLOORS = (Fraction(0), Fraction(1, 10))
SLACK = Fraction(1, 4096)
MIX_MARGIN = Fraction(1, 65536)
ADDITION_THRESHOLD = 2.**-20
ACTIVE_CAP = 4_096
MAX_ROUNDS = 7
OPT_CALLS = 96
SEARCH_SECONDS = 100
DUAL_SECONDS = 90
PRIMAL_SECONDS = 120
NEAR_RATIO = Fraction(21, 20)


class Budget(Exception):
    pass


def need(condition, why):
    if not condition:
        raise ValueError("e608-" + why)


def live(end):
    if perf_counter() >= end:
        raise Budget


class SignedOperator:
    def __init__(self, study):
        self.s = study
        self.group = study.groups[study.pos]
        need(np.array_equal(self.group, study.groups[study.neg]) and np.all(np.diff(self.group)>=0)
             and len(self.group)==study.m, "original_comparison_endpoint_order")
        self.comp_starts = np.searchsorted(self.group, np.arange(study.ends+1))
        need(np.all(np.diff(self.comp_starts)>0), "nonempty_endpoint_comparison_sets")

    def active_scale(self, active):
        s = self.s
        dif = s.keys[s.pos[active]] - s.keys[s.neg[active]]
        return np.linalg.norm(s.q[self.group[active]],axis=1)*np.linalg.norm(dif,axis=1)

    def unnormalized_matrix(self, active, multiplier):
        s = self.s
        signed = (np.bincount(s.pos[active],weights=multiplier,minlength=len(s.keys)) -
                  np.bincount(s.neg[active],weights=multiplier,minlength=len(s.keys)))
        rows = np.empty_like(s.q)
        for row, lo, hi in zip(rows,s.starts[:-1],s.starts[1:],strict=True):
            row[:] = signed[lo:hi] @ s.keys[lo:hi]
        return s.q.T @ rows

    def score_change(self, matrix, active=None):
        s = self.s
        scores = s.scores(s.q @ matrix)
        return (scores[s.pos]-scores[s.neg] if active is None else
                scores[s.pos[active]]-scores[s.neg[active]])

    def additions(self, deficits, present, cap):
        find = np.where(present, -np.inf, deficits)
        selected = []
        for lo, hi in zip(self.comp_starts[:-1],self.comp_starts[1:],strict=True):
            j = int(lo+np.argmax(find[lo:hi]))
            if find[j] > ADDITION_THRESHOLD:
                selected.append(j)
        indices = np.asarray(selected,dtype=np.int64)
        if not len(indices):
            return indices
        order = np.lexsort((indices,-find[indices]))
        ordered = indices[order]
        kept = ordered[self.active_scale(ordered)>0.]
        return kept[:cap]


def restricted(op, active, norm, start, target, deadline):
    calls = 0
    best = None
    minimum = float("inf")
    wanted = target[active]/norm

    def objective(nu):
        nonlocal calls,best,minimum
        live(deadline)
        if calls >= OPT_CALLS:
            raise Budget
        calls += 1
        c = op.unnormalized_matrix(active,nu/norm)
        value = .5*float(np.sum(c*c))-float(nu@wanted)
        grad = op.score_change(c,active)/norm-wanted
        if isfinite(value) and (nu>=0.).all() and np.isfinite(grad).all() and value < minimum:
            best,minimum = nu.copy(), value
        return value,grad

    try:
        with np.errstate(over="ignore",invalid="ignore"):
            outcome = minimize(objective,start,method="L-BFGS-B",jac=True,bounds=Bounds(0.,np.inf),
                               options={"maxfun":OPT_CALLS,"maxiter":OPT_CALLS,"maxcor":12,
                                        "maxls":16,"ftol":2.**-36,"gtol":2.**-22})
        status = int(outcome.status)
    except Budget:
        status = "bounded_call_or_clock_stop"
    return best,status,calls


def search(op, floor, deadline):
    s = op.s
    proposal = float(floor+SLACK)-s.backbone
    demand = float(floor)-s.backbone
    primal = np.zeros((s.d,s.d),np.float64)
    numerical = float(np.max(demand))
    primal_key = (0,0.,numerical) if numerical <= 0. else (1,numerical,0.)
    active = np.empty(0,np.int64)
    nu = np.empty(0,np.float64)
    prior = primal.copy()
    present = np.zeros(s.m,dtype=np.bool_)
    dual = None
    dual_value = 0.
    rows = []
    status = "bounded_rounds"
    for _ in range(MAX_ROUNDS):
        try:
            live(deadline)
        except Budget:
            status = "bounded_clock"
            break
        added = op.additions(proposal-op.score_change(prior),present,ACTIVE_CAP-len(active))
        if not len(added):
            status = "working_cap" if len(active)>=ACTIVE_CAP else "no_qualifying_additions"
            break
        present[added] = True
        active = np.r_[active,added]
        nu = np.r_[nu,np.zeros(len(added),np.float64)]
        norm = op.active_scale(active)
        multiplier, notice, calls = restricted(op,active,norm,nu,proposal,deadline)
        if multiplier is None:
            status = "no_finite_restricted_iterate"
            break
        nu = multiplier
        lam = nu/norm
        w = op.unnormalized_matrix(active,lam)
        need(np.isfinite(w).all() and (lam>=0.).all() and np.isfinite(lam).all(),
             "nonfinite_restricted_proposal")
        norm_sq = float(np.sum(w*w))
        shortfall = float(np.max(demand-op.score_change(w)))
        objective = float(2*(lam@demand[active])-norm_sq)
        key = (0,norm_sq,shortfall) if shortfall <= 0. else (1,shortfall,norm_sq)
        if key < primal_key:
            primal_key,primal,numerical = key,w.copy(),shortfall
        if objective > dual_value:
            dual = np.zeros(s.m,np.float64)
            dual[active] = lam
            dual_value = objective
        prior = w
        rows.append({"active_comparisons":len(active),"added":len(added),"calls":calls,"solver_status":notice,
                     "full_max_numeric_shortfall":shortfall,"proposal_squared_norm":norm_sq,
                     "target_floor_nominal_squared_dual":objective})
        if perf_counter()>=deadline:
            status = "bounded_clock"
            break
    return primal,dual,{"rounds":rows,"status":status,"chosen_full_max_numeric_shortfall":numerical,
                        "chosen_nominal_squared_dual":dual_value}


def squared_energy(wire):
    matrix,den,_ = wire
    return Fraction(sum(int(a)**2 for a in matrix.flat),den**2)


def mixed_upper(candidate, ca, parent, pa, floor, anchor_buffer, stop):
    if min(ca) > floor:
        return None
    target = floor+MIX_MARGIN
    scale = max(Fraction(1),(floor+anchor_buffer)/min(pa))
    w = (target-min(ca))/(scale*min(pa)-min(ca))
    need(0 <= w <= 1 and len(ca)==len(pa), "exact_bounded_convex_mixture")
    minimum = min((1-w)*a+w*scale*b for a,b in zip(ca,pa,strict=True))
    need(minimum >= target > floor, "strict_original_roster_mixture")
    a,ad,_ = candidate
    b,bd,_ = parent
    acoef,bcoef,diag = (1-w)/ad,w*scale/bd,w*(scale-1)
    common = lcm(acoef.denominator,bcoef.denominator,diag.denominator)
    A,B,C = (int(frac*common) for frac in (acoef,bcoef,diag))
    d = len(a)
    energy = 0
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if i%8 == 0:
            live(stop)
        energy += sum((A*int(c)+B*int(p)+(C if i==j else 0))**2
                      for j,(c,p) in enumerate(zip(x,y,strict=True)))
    return {"method":"exact_rational_mix_with_historical_anchor","original_endpoints_verified":len(ca),
            "minimum_raw_margin_certified_lower_exact":str(minimum),
            "squared_norm_upper_exact":str(Fraction(energy,common**2)),
            "anchor_effective_scale_exact":str(scale),"mix_coefficient_exact":str(w),
            "anchor_proposal_buffer_exact":str(anchor_buffer)}


def floor_bound(dual, floor, parent604):
    return parent604.witness(floor-Fraction(dual[0]),dual[1])[0]


def report_bracket(lower, upper, old_lower, old_upper, parent604):
    if upper is not None:
        new_upper = Fraction(upper["squared_norm_upper_exact"])
        need(lower <= new_upper, "exact_new_lower_below_constructive_upper")
    else:
        new_upper = None
    lo = max(lower,old_lower)
    hi = min(x for x in (new_upper,old_upper) if x is not None)
    need(0 <= lo <= hi, "exact_combined_lower_below_constructive_upper")
    return {"new_squared_norm_lower_exact":str(lower),"new_upper":upper,
            "inherited_squared_norm_lower_exact":str(old_lower),"inherited_squared_norm_upper_exact":str(old_upper),
            "best_squared_norm_lower_exact":str(lo),"best_squared_norm_upper_exact":str(hi),
            "best_norm_lower_strict_decimal":parent604.format_ticks(parent604.exact_ticks(lo,True)) if lo else None,
            "best_norm_upper_outward_decimal":parent604.format_ticks(parent604.exact_ticks(hi,False)),
            "strictly_tighter_lower_than_historical":lower>old_lower,
            "strictly_tighter_upper_than_historical":new_upper is not None and new_upper<old_upper,
            "best_upper_is_new":new_upper is not None and new_upper<old_upper,
            "certified_upper_at_most_1p05_lower":lo>0 and hi<=NEAR_RATIO**2*lo}
