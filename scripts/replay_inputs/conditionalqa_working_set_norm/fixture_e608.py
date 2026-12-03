"""Independent rational primal/dual and generated historical-replay fixtures."""

from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from time import perf_counter
from types import SimpleNamespace
import json

import numpy as np
from threadpoolctl import threadpool_limits

import search_e608 as m
import owner_e608 as owner


def dense_exact(panel, matrix):
    def score(q, k):
        return sum(F(float(q[i]))*(int(i==j)+matrix[i][j])*F(float(k[j]))
                   for i,j in product(range(panel.dims),repeat=2))

    by_endpoint = []
    comparisons = []
    for i,(lo,hi) in enumerate(zip(panel.starts[:-1],panel.starts[1:],strict=True)):
        positives = [score(panel.q[i],panel.source_keys[j]) for j in range(lo,hi) if panel.signs[j]==1]
        negatives = [score(panel.q[i],panel.source_keys[j]) for j in range(lo,hi) if panel.signs[j]==-1]
        cmp = [a-b for a,b in product(positives,negatives)]
        by_endpoint.append(min(cmp))
        comparisons.extend(cmp)
    return by_endpoint,comparisons


def wire_mat(wire):
    mat,den,_ = wire
    return [[F(int(v),den) for v in row] for row in mat]


def axis_panel():
    return SimpleNamespace(q=np.eye(2,dtype=np.float64), source_queries=np.eye(2,dtype=np.float32),
                           source_keys=np.array([[0,0],[1,1],[1,-1],[0,0],[0,2]],np.float32),
                           starts=np.array([0,3,5],np.int64),groups=np.array([0,0,0,1,1],np.int64),
                           signs=np.array([1,-1,-1,1,-1],np.int8),dims=2)


def stored_bounds(p):
    return {"lower":{"comparison_occurrences":p,"floors":{str(g):{"squared_norm_lower_exact":"1"} for g in m.FLOORS}},
            "scaled_upper":{"floors":{str(g):{"squared_norm_upper_exact":"100"} for g in m.FLOORS}}}


def arithmetic_tests(owner583,modules,e599,dual604,up):
    panel=axis_panel()
    exact,raw,_=modules
    s=e599.Study(panel)
    op=m.SignedOperator(s)
    chosen=np.arange(s.m,dtype=np.int64)
    w=np.array([[21,-11],[16,1]],np.float64)
    lam=np.array([1.,2.,3.])
    c=op.unnormalized_matrix(chosen,lam)
    assert float(lam@op.score_change(w))==float(np.sum(w*c)) and np.array_equal(c,[[-3,1],[0,-6]])
    _, independent=dense_exact(panel,[[F(int(x)) for x in row] for row in w])
    assert [F(float(b+j)) for b,j in zip(s.backbone,op.score_change(w),strict=True)]==independent
    base=s.backbone.copy()
    selection=np.zeros(s.m,dtype=np.bool_)
    assert np.array_equal(op.additions(-base,selection,3),[2,0])
    selection[[2,0]]=True
    assert np.array_equal(op.additions(-base,selection,2),[1])

    # Exact optimum solves first-row max of the two opposing constraints and the second row independently.
    summary=owner.certify(panel,owner583,modules,e599,stored_bounds(s.m),{},dual604,up)
    for floor in m.FLOORS:
        optimum=(floor+1)**2+(floor/2+1)**2
        stage=summary["floors"][str(floor)]
        lower=F(stage["best_squared_norm_lower_exact"])
        upper=F(stage["best_squared_norm_upper_exact"])
        assert optimum-F(1,10000)<lower<=optimum<=upper<optimum+F(1,500)
        assert stage["new_upper"]["method"]=="direct_dyadic_verified"
        assert F(stage["new_upper"]["minimum_raw_margin_certified_lower_exact"])>floor
        assert stage["certified_upper_at_most_1p05_lower"]
        assert len(summary["search"][str(floor)]["rounds"])>=2

    cand=exact.residual_wire(-np.eye(2))
    anc=exact.residual_wire(np.diag([-2.,-3.]))
    cm=up.raw_margins(panel,cand,exact,perf_counter()+10)
    am=up.raw_margins(panel,anc,exact,perf_counter()+10)
    ce,ae=(wire_mat(value) for value in (cand,anc))
    assert list(cm)==dense_exact(panel,ce)[0]==[0,0]
    assert list(am)==dense_exact(panel,ae)[0]==[1,4]
    exact_mix_checks=0
    for floor,buffer in product(m.FLOORS,(m.SLACK,F(1,4),F(2))):
        result=m.mixed_upper(cand,cm,anc,am,floor,buffer,perf_counter()+10)
        w=F(result["mix_coefficient_exact"])
        scale=F(result["anchor_effective_scale_exact"])
        combined=[[(1-w)*ce[i][j]+w*(scale*ae[i][j]+(scale-1)*int(i==j))
                   for j in range(2)] for i in range(2)]
        rows,pairs=dense_exact(panel,combined)
        actual=F(result["minimum_raw_margin_certified_lower_exact"])
        assert min(pairs)==min(rows)==actual>floor
        assert sum(x*x for row in combined for x in row)==F(result["squared_norm_upper_exact"])
        exact_mix_checks+=1
    assert m.mixed_upper(anc,am,anc,am,m.FLOORS[0],m.SLACK,perf_counter()+10) is None

    fallback=m.report_bracket(F(0),None,F(1),F(100),dual604)
    assert not fallback["certified_upper_at_most_1p05_lower"] and fallback["best_squared_norm_upper_exact"]=="100"
    _,duals,budget=m.search(op,F(1,10),perf_counter()-1)
    assert duals is None and budget["status"]=="bounded_clock"
    missing=SimpleNamespace(**vars(panel))
    missing.source_keys=missing.source_keys.copy()
    missing.source_keys[1]=missing.source_keys[0]
    impossible_op=m.SignedOperator(e599.Study(missing))
    assert impossible_op.active_scale(np.arange(s.m,dtype=np.int64))[0]==0.
    impossible_margins=up.raw_margins(missing,anc,exact,perf_counter()+10)
    assert impossible_margins[0]==0
    return {"known_optimum_floors_bracketed":2,"working_expansion_needed_and_observed":True,
            "identical_key_zero_atom_retained_in_verification":True,"explicit_wall_stop":True,
            "independent_exact_mix_checks":exact_mix_checks,
            "direct_and_historical_fallback_routes_checked":True,"adjoint_and_exact_dyadic_oracle_checked":True}


def inherited_test(owner583,modules,up):
    exact,raw,dense=modules
    q=np.eye(2,dtype=np.float32)
    bank=np.array([[.03125,0],[0,.0625],[.5,.5],[-.5,0]],np.float32)
    twin=owner583.work.Twin(q,bank,((0,),(1,)))
    _,panel,_=owner583.work.panels((twin,),exact,raw)
    w,_=owner583.work.proposal(panel,dense,exact,perf_counter()+30)
    wire=exact.residual_wire(w)
    report=owner583.work.exact_candidate(panel,wire,exact,raw,perf_counter()+30)
    historic={"status":"exact_full_roster_certificate",**report}
    anchor_prior={"new_raw_residual_wire_sha256":wire[2],"exact_raw_minimum_gap":report["exact_raw_minimum_gap"]}
    found,actual,good=owner.inherit_anchor(panel,owner583,modules,up,historic,anchor_prior)
    assert good=="exact_original_anchor_replayed" and found[2]==wire[2]
    assert dense_exact(panel,wire_mat(found))[0]==list(actual)
    bad={**anchor_prior,"new_raw_residual_wire_sha256":"0"*64}
    plus={**historic,"exact_raw_minimum_gap":"0"}
    assert owner.inherit_anchor(panel,owner583,modules,up,historic,bad)[0] is None
    assert owner.inherit_anchor(panel,owner583,modules,up,plus,anchor_prior)[0] is None
    return {"rechecked_regenerated_anchor_from_pinned_source":True,
            "historical_bad_wire_and_certificate_rejected":True}


def main():
    p=ArgumentParser(description=__doc__)
    for source in ("e604","e599","e583","e501","e506","e510"):
        p.add_argument("--"+source+"-source",type=Path,required=True)
    a=p.parse_args()
    owner604,dual604,up=owner.inherited(a.e604_source)
    e599=owner604.stage_e599(a.e599_source)
    objectargs={f"{n}_source":getattr(a,f"{n}_source") for n in ("e501","e506","e510")}
    owner583,modules,_=e599.parent_source(a.e583_source,objectargs)
    with threadpool_limits(limits=2):
        r={"generated_only":True,**arithmetic_tests(owner583,modules,e599.work,dual604,up),
           **inherited_test(owner583,modules,up)}
    print(json.dumps(r,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
