"""Generated rational proofs of acceptance and an 802 × 384 matrix-free stress profile."""

from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter
from types import SimpleNamespace
import json
import os
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import guard_e612 as guard
import owner_e612 as owner
import search_e612 as w


def panel(q, keys, flags):
    starts = np.r_[0,np.cumsum([len(x) for x in keys])].astype(np.int64)
    signs = np.concatenate(flags).astype(np.int8)
    sizes = [(int(np.sum(row==1)),int(np.sum(row==-1))) for row in flags]
    return SimpleNamespace(q=q.astype(np.float64),source_queries=q,
                           source_keys=np.concatenate(keys),starts=starts,signs=signs,
                           groups=np.repeat(np.arange(len(q),dtype=np.int64),np.diff(starts)),
                           dims=q.shape[1],m=sum(a*b for a,b in sizes))


def axis():
    q = np.eye(2,dtype=np.float32)
    k = [np.array([[0,0],[1,1],[1,-1]],np.float32), np.array([[0,0],[0,2]],np.float32)]
    return panel(q,k,[np.array([1,-1,-1]),np.array([1,-1])])


def independently_score(source, wire):
    num,den,_ = wire
    x = [[F(int(value),den)+int(i==j) for j,value in enumerate(row)] for i,row in enumerate(num)]
    all_gaps = []
    for i,(lo,hi) in enumerate(zip(source.starts[:-1],source.starts[1:],strict=True)):
        row = [sum(F(float(source.q[i,a]))*x[a][b]*F(float(key[b]))
                   for a,b in product(range(source.dims),repeat=2)) for key in source.source_keys[lo:hi]]
        all_gaps.append([a-b for a,fa in zip(row,source.signs[lo:hi],strict=True) if fa==1
                         for b,fb in zip(row,source.signs[lo:hi],strict=True) if fb==-1])
    return all_gaps


def fictional_history(upper):
    return {str(f):{"best_squared_norm_lower_exact":"0","best_squared_norm_upper_exact":str(upper)}
            for f in w.FLOORS}


def small(modules, anc, legacy, dual):
    exact,raw,_ = modules
    p = axis()
    signed_panel = SimpleNamespace(**vars(p))
    signed_panel.m = len(p.signs)
    assert owner.signed_geometry(signed_panel)==(5,3)
    reference = w.ExactMargins(p,exact,raw,perf_counter()+15)
    op = w.FullOperator(legacy.SignedOperator(anc.Study(p)))
    weights = np.array([1.,2.,3.])
    trial = np.array([[21.,-11.],[16.,1.]])
    lhs = float(weights@op.grad(trial))
    rhs = float(np.sum(op.matrix(weights)*trial))
    assert abs(lhs-rhs) <= 2.**-45 and op.zero==0
    summary = w.certify(p,modules,anc,legacy,fictional_history(100),dual)
    for floor in w.FLOORS:
        optimum = (floor+1)**2+(floor/2+1)**2
        saved = summary["floors"][str(floor)]
        lo,hi = map(F,(saved["best_squared_norm_lower_exact"],saved["best_squared_norm_upper_exact"]))
        assert optimum-F(1,10000)<lo<=optimum<=hi<optimum+F(1,100), (floor, float(lo),float(hi))
        exact_direct = saved["best_new_direct_upper"]
        assert exact_direct["method"]=="direct_dyadic_verified" and saved["direct_upper_improves_e608"]
        assert hi<=F(exact_direct["squared_norm_upper_exact"])<optimum+F(1,100)
        assert saved["certified_upper_at_most_1p05_lower"]

    wire = exact.residual_wire(-1.03125*np.eye(2))
    gaps = reference.margins(wire,perf_counter()+15)
    assert gaps == tuple(min(x) for x in independently_score(p,wire)) == (F(1,32),F(1,16))
    disposition, witness = w.primal_check(wire,gaps,F(1,10),legacy.squared_energy)
    assert disposition["exact_endpoints_at_or_below_floor"] == 2
    assert witness["method"] == "exact_dyadic_effective_scale"
    factor = F(witness["scale_exact"])
    x,d,_ = wire
    y = factor.numerator*x+(factor.numerator-factor.denominator)*d*np.eye(2,dtype=np.int64)
    scaled = y,factor.denominator*d,"independent_fixture"
    all_scaled_gaps = independently_score(p,scaled)
    assert all(min(z)>F(1,10) for z in all_scaled_gaps)
    assert F(witness["minimum_raw_margin_exact"])==min(map(min,all_scaled_gaps))
    assert F(witness["squared_norm_upper_exact"])==legacy.squared_energy(scaled)
    assert reference.margins(scaled,perf_counter()+15)==tuple(map(min,all_scaled_gaps))
    assert w.primal_check(wire,gaps,F(1,32),legacy.squared_energy)[0]["exact_endpoints_at_or_below_floor"]==1
    capwire = exact.residual_wire(-(1+2.**-20)*np.eye(2))
    capgap = reference.margins(capwire,perf_counter()+15)
    assert w.primal_check(capwire,capgap,F(1,10),legacy.squared_energy)[1] is None

    impossible = panel(np.eye(2,dtype=np.float32),
                       [np.zeros((2,2),np.float32),np.array([[0,0],[0,2]],np.float32)],
                       [np.array([1,-1]),np.array([1,-1])])
    bad_op = w.FullOperator(legacy.SignedOperator(anc.Study(impossible)))
    assert bad_op.zero == 1 and len(bad_op.ix)==1
    bad_proposals, log = w.propose(bad_op,F(0))
    assert log["nominal_correction_started_from"]!="not_needed_nominal_buffer_pass"
    checker = w.ExactMargins(impossible,exact,raw,perf_counter()+15)
    for candidate in bad_proposals:
        trial_wire = exact.residual_wire(candidate["matrix"])
        fails = checker.margins(trial_wire,perf_counter()+15)
        assert fails[0]==0 and w.primal_check(trial_wire,fails,F(0),legacy.squared_energy)[1] is None
    assert w.solve(op,np.zeros(op.study.m),np.zeros(len(op.ix)),perf_counter()-1)==(
        None,{"calls":0,"status":"bounded_call_or_clock_stop"})
    try:
        legacy.report_bracket(F(10),None,F(1),F(9),dual)
    except ValueError:
        pass
    else:
        raise AssertionError("an inconsistent aggregate interval was accepted")
    child = [sys.executable,"-B","-c","from time import sleep; sleep(.5)"]
    try:
        guard.run_guarded(child,.05,os.environ)
    except TimeoutExpired:
        pass
    else:
        raise AssertionError("the external wall watchdog returned without stopping the child")
    assert guard.run_guarded([sys.executable,"-B","-c","raise SystemExit(7)"],5,os.environ)==7
    return {"generated_only":True,"known_optima_exactly_bracketed":2,"external_wall_watchdog_checked":True,
            "independent_rational_direct_and_effective_rescaling":True,
            "strict_tie_rejected_and_dose_cap_checked":True,"adjoint_checked":True,
            "probed_full_correction_and_immutable_zero_atom":True,"inconsistent_bracket_and_clock_rejected":True,"raw_row_vs_expanded_count_fixture":[5,3]}


def profile(modules, anc, legacy, dual):
    rng = np.random.default_rng(612011)
    n,d = 802,384
    q64 = rng.standard_normal((n,d))
    q = (q64/np.linalg.norm(q64,axis=1,keepdims=True)).astype(np.float32)
    keys,signs = [],[]
    for i,query in enumerate(q):
        negative = 5 if i<77 else 4
        flags = np.r_[np.ones(4,np.int8),-np.ones(negative,np.int8)]
        amplitude = rng.uniform(.16,.32)
        x = rng.standard_normal((len(flags),d))*.044 - amplitude*flags[:,None]*query[None,:]
        keys.append(x.astype(np.float32))
        signs.append(flags)
    p = panel(q,keys,signs)
    assert p.m == 13_140
    exact,raw,_ = modules
    elapsed = perf_counter()
    oracle = w.ExactMargins(p,exact,raw,perf_counter()+90)
    planted = exact.residual_wire(-2.*np.eye(d))
    gaps = oracle.margins(planted,perf_counter()+90)
    assert len(gaps)==n and min(gaps)>F(1,10)
    planted_norm_squared = legacy.squared_energy(planted)
    assert planted_norm_squared==4*d
    del oracle
    result = w.certify(p,modules,anc,legacy,fictional_history(planted_norm_squared),dual)
    stages = result["rounded_primal_dispositions"]
    for level in w.FLOORS:
        row = result["floors"][str(level)]
        assert row["best_new_direct_upper"] is not None and row["direct_upper_improves_e608"], row
        assert row["best_new_direct_upper"]["original_endpoints_verified"]==802
    return {"generated_only":True,"seed":612011,"dimensions":d,"endpoints":n,"comparisons":p.m,
            "planted_reference_squared_norm":str(planted_norm_squared),
            "generated_inputs_sha256":sha256(p.source_queries.astype("<f4").tobytes()+
                                                 p.source_keys.astype("<f4").tobytes()+
                                                 p.signs.tobytes()).hexdigest(),
            "exact_planted_minimum_margin":str(min(gaps)),"status_counts":{
                name:sum(x["status"]==name for x in stages.values())
                for name in sorted({x["status"] for x in stages.values()})},
            "wall_seconds":perf_counter()-elapsed,"peak_rss_bytes":w.peak_rss(),
            "cpu_threads_max":max(x["num_threads"] for x in threadpool_info()),
            "floors":result["floors"],"search":result["search"],
            "phase_wall_seconds":result["phase_wall_seconds"]}


def verify_safe_history(paths, owner608, owner604, owner599, orig):
    stable = (owner599.E583_AGGREGATE,owner608.E604_AGGREGATE,owner.E608_AGG)
    original = []
    for path,pin in zip(paths,stable,strict=True):
        data = path.read_bytes()
        assert sha256(data).hexdigest()==pin
        original.append(json.loads(data))
    parent,e604,e608 = original

    def check(actual, expected, reason):
        assert all(actual.get(key)==value for key,value in expected.items()),reason

    common = SimpleNamespace(HELD="project-held-original-author-train",check=check)
    assert common.HELD==parent["role"]==e604["role"]==e608["role"]
    owner.admit_history(e608,e604,parent,common,owner608,owner604,owner599,orig)
    for i,key,incorrect in ((0,"raw_constraints",owner.EXPANDED_COMPARISONS),
                            (1,"comparison_occurrences",owner.RAW_SIGNED_ROWS)):
        wrong = deepcopy(original)
        wrong[i]["result" if i==0 else "lower"][key] = incorrect
        try:
            owner.admit_history(wrong[2],wrong[1],wrong[0],common,owner608,owner604,owner599,orig)
        except ValueError as error:
            assert str(error)=="e612-separate_historical_signed_rows_and_expanded_comparisons"
        else:
            raise AssertionError("interchanged historical geometry counters were accepted")
    return {"three_exact_safe_aggregate_receipts":True,"signed_key_rows_e583":owner.RAW_SIGNED_ROWS,
            "expanded_signed_comparisons_e604_e608":owner.EXPANDED_COMPARISONS,
            "schema_swap_negative_checks":2}


def main():
    p = ArgumentParser(description=__doc__)
    for source in ("e608","e604","e599","e583","e501","e506","e510"):
        p.add_argument("--"+source+"-source",type=Path,required=True)
    p.add_argument("--width-profile",action="store_true")
    p.add_argument("--safe-history",type=Path,nargs=3,metavar=("E583","E604","E608"))
    args = p.parse_args()
    owner608,legacy = owner.load_e608(args.e608_source)
    owner604,dual,_ = owner608.inherited(args.e604_source)
    anc = owner604.stage_e599(args.e599_source)
    source_aliases = {name:getattr(args,name) for name in ("e501_source","e506_source","e510_source")}
    orig,modules,_ = anc.parent_source(args.e583_source,source_aliases)
    with threadpool_limits(limits=2):
        if args.safe_history:
            result = verify_safe_history(args.safe_history,owner608,owner604,anc,orig)
        else:
            result = profile(modules,anc.work,legacy,dual) if args.width_profile else small(modules,anc.work,legacy,dual)
    print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    main()
