#!/usr/bin/env python3
"""Numerical witnesses for fixed-read least squares and exact hard-route cells."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


PROTOCOL_SHA = "0c90e7f9af7a9e1432cbc74eba158ddada183ba05e75538972ade2dfd05fecd3"
PROOF = "scripts/replay_inputs/fixed_read_least_squares/FixedReadLeastSquares.lean"


@dataclass(frozen=True)
class Fixture:
    name: str
    layout: str
    seed: int | None
    nominal_q: float
    initial: np.ndarray
    read: np.ndarray
    target: float
    step: float
    alternate_read: np.ndarray
    alternate_target: float
    alternate_step: float
    probes: np.ndarray
    bias: np.ndarray
    top_k: int
    horizon: int


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data,allow_nan=False,sort_keys=True,indent=2)+"\n")


def data_digest(fixture):
    hasher = sha256()
    scalar = np.asarray((fixture.nominal_q, fixture.target, fixture.step, fixture.alternate_target,
                         fixture.alternate_step,fixture.top_k,fixture.horizon),dtype="<f8")
    for item in (scalar, fixture.initial, fixture.read, fixture.alternate_read, fixture.probes, fixture.bias):
        value = np.asarray(item, dtype="<f8", order="C")
        hasher.update(json.dumps(value.shape,separators=(",",":")).encode())
        hasher.update(value.tobytes())
    return hasher.hexdigest()


def generated(plan, seed, shape, shrink_index, layout_index):
    d,m,k = (shape[key] for key in ("parameters","choices","top_k"))
    q = plan["target_shrink"][shrink_index]
    layout = plan["layouts"][layout_index]
    stream = [plan["generator_entropy"],seed,d,shrink_index,layout_index]
    rng = np.random.default_rng(np.random.SeedSequence([*stream,11]))
    router = np.random.default_rng(np.random.SeedSequence([*stream,17]))
    a = rng.standard_normal(d)
    a *= rng.uniform(.55,1.8)/np.linalg.norm(a)
    initial = rng.normal(0,.35,d)
    r0 = rng.uniform(.35,1.5)*rng.choice((-1.,1.))
    target = float(a@initial-r0)
    A = float(a@a)
    step = float(np.nextafter(1/A,0.0)) if q==0 else (1-q)/A
    realized_q = 1-step*A
    assert (realized_q >= 0) == (q >= 0)
    alternate = rng.standard_normal(d)
    alternate *= rng.uniform(.7,1.4)/np.linalg.norm(alternate)
    alternate_step = .5/float(alternate@alternate)
    alternate_target = float(rng.choice((-1.,1.))*rng.uniform(4.,6.))
    probes = router.normal(0,.8,(m,d))
    bias = router.normal(0,.45,m)
    if layout == "unstructured":
        horizon = int(router.choice(plan["horizons"]["unstructured"]))
    else:
        if layout in ("stable","cross"):
            horizon = int(router.choice(plan["horizons"][layout]))
        else:
            horizon = int(router.choice(plan["horizons"]["hidden_negative" if q<0 else "tail_nonnegative"]))
        max_beta = 1-realized_q**(1 if q<0 else horizon)
        if layout == "stable":
            beta_cross = router.uniform(2.,2.20)
        elif layout == "cross":
            beta_cross = router.uniform(.35,.8)*max_beta
        elif q<0:
            beta_cross = (1+max_beta)/2
        elif q>0:
            beta_cross = (max_beta+1-realized_q**(horizon-1))/2
        else:
            beta_cross = .63
        ids = router.permutation(m)
        keep,key,edge = ids[:k],ids[0],ids[k]
        score0 = router.uniform(.1,.5,m)
        score0[keep] = router.uniform(1.3,1.7,k)
        score0[key] = 1.
        edge_gap = router.uniform(.18,.4)
        score0[edge] = 1-edge_gap
        slope = router.uniform(-.035,.035,m)
        slope[key] = 0.
        slope[edge] = edge_gap/beta_cross
        v = -(r0/A)*a
        probes += ((slope-probes@v)/(v@v))[:,None]*v
        bias = score0-probes@initial
    return Fixture(f"{seed}-{d}-{shrink_index}-{layout}",layout,seed,q,initial,a,target,step,alternate,
                   alternate_target,alternate_step,probes,bias,k,horizon)


def predictable(plan):
    def small(name,q,slope,intercept,horizon,alternate_target=-1.):
        return Fixture(name,"fixture",None,q,np.array([1.]),np.array([1.]),0.,1-q,np.array([1.]),
                       alternate_target,.5,np.array([[slope],[0.]]),np.array([intercept,0.]),1,horizon)

    rows = (
        small("monotone_stable",.5,.9,.1,16),
        small("monotone_final_step_crossing",.5,1.,-3/16,3),
        small("oscillatory_hidden_crossing",-.5,.9,.1,2),
        small("oscillatory_stable",-.5,.05,1.,16),
        small("oscillatory_crossing_but_old_residual_converges",-.5,.9,.1,8,0.),
        small("zero_shrink_stable",0.,.9,.1,16),
        small("endpoint_tie_stable_by_index",.5,1.,-.25,2),
    )
    assert [r.name for r in rows] == plan["fixtures"]
    return rows


def scores(fixture,state):
    return fixture.bias+fixture.probes@state


def top(scores_at_step,k):
    return tuple(sorted(np.argsort(-scores_at_step,kind="stable")[:k].tolist()))


def gd(state, read, target, scale):
    return state-(scale*(float(read@state)-target))*read


def direct(f, n, reroute):
    keep = top(scores(f,f.initial), f.top_k)
    weights, selections = [f.initial.copy()], []
    for j in range(n+1):
        state = weights[-1]
        chosen = top(scores(f,state),f.top_k)
        selections.append(chosen)
        if j==n:
            break
        if reroute and chosen != keep:
            weights.append(gd(state,f.alternate_read,f.alternate_target,f.alternate_step))
        else:
            weights.append(gd(state,f.read,f.target,f.step))
    return np.stack(weights),selections


def scaled_distance(a,b):
    return float(np.max(np.abs(a-b))) / max(1.,float(np.max(np.abs(b))))


def endpoint_test(f,plan):
    n = f.horizon
    A = float(f.read@f.read)
    q = 1-f.step*A
    assert abs(q)<1 and A>0
    r0 = float(f.read@f.initial)-f.target
    assert r0!=0
    powers = np.array([q**t for t in range(n+2)],dtype=np.float64)
    alpha = (1-powers)/A
    coefficients = alpha*r0
    analytic = f.initial[None,:]-coefficients[:,None]*f.read[None,:]
    predicted_residual = powers*r0
    predicted_scores = scores(f,f.initial)[None,:]-coefficients[:,None]*(f.probes@f.read)[None,:]
    fixed, fixed_routes = direct(f,n+1,False)
    actual, actual_routes = direct(f,n+1,True)
    fixed_scores = np.stack([scores(f,s) for s in fixed])
    keep = fixed_routes[0]
    outside = sorted(set(range(len(f.bias)))-set(keep))
    margin = fixed_scores[:,keep].min(axis=1)-fixed_scores[:,outside].max(axis=1)
    analytic_margin = predicted_scores[:,keep].min(axis=1)-predicted_scores[:,outside].max(axis=1)
    iterative_residual = np.array([float(f.read@s)-f.target for s in fixed],dtype=np.float64)
    movement = np.linalg.norm(fixed[1:n+1]-fixed[:n],axis=-1).sum()
    if q>=0:
        expected_length = alpha[n]*abs(r0)*np.sqrt(A)
    else:
        expected_length = f.step*abs(r0)*np.sqrt(A)*(1-abs(q)**n)/(1-abs(q))
    errors = {"iterate":scaled_distance(fixed,analytic),"residual":scaled_distance(iterative_residual,predicted_residual),
              "residual_recurrence":scaled_distance(iterative_residual[1:],q*iterative_residual[:-1]),
              "affine_scores":scaled_distance(fixed_scores,predicted_scores),
              "read_line_scores":scaled_distance(np.stack([scores(f,s) for s in analytic]),predicted_scores),
              "cumulative_path_length":scaled_distance(movement,expected_length)}
    assert max(errors.values())<=plan["thresholds"]["absolute_plus_relative_scaled_max"]
    min_gap = float(np.min(np.abs(margin[:n+1])))
    no_tie = min_gap>plan["thresholds"]["strict_gap_admission_guard"]
    if f.seed is not None:
        assert no_tie, f.name
    naive = bool(analytic_margin[0]>0 and analytic_margin[n]>0)
    certified = q>=0 and naive
    extremal_index = 1 if q<0 else n
    extremal = bool(analytic_margin[0]>0 and analytic_margin[extremal_index]>0)
    fixed_first = next((i for i,x in enumerate(fixed_routes[:n+1]) if x!=keep),None)
    actual_first = next((i for i,x in enumerate(actual_routes[:n+1]) if x!=keep),None)
    assert fixed_first==actual_first
    stable = actual_first is None
    prefix = n+1 if stable else actual_first+1
    assert np.array_equal(fixed[:prefix],actual[:prefix])
    departure = None
    if not stable:
        departure = float(np.linalg.norm(actual[prefix]-fixed[prefix]))
        assert departure>=plan["thresholds"]["minimum_observed_state_departure_at_first_changed_update"]
    if no_tie:
        assert extremal==stable
        if q>=0:
            assert certified==stable
    else:
        assert f.name=="endpoint_tie_stable_by_index" and min_gap==0
    if f.layout=="stable":
        assert stable
    if f.layout=="cross":
        assert not stable
    if f.layout=="tail_or_hidden":
        assert actual_first==(n if f.nominal_q>0 else 1)
        if q<0:
            assert naive
    return {"fixture":f.name,"layout":f.layout,"seed":f.seed,"dimension":len(f.read),"candidates":len(f.bias),"top_k":f.top_k,
            "normalized_step":float(f.step*A),"shrink":q,"horizon":n,"scaled_max_errors":errors,
            "minimum_nominal_absolute_gap":min_gap,"no_near_ties":no_tie,
            "initial_gap":float(margin[0]),"first_step_gap":float(margin[1]),"horizon_gap":float(margin[n]),
            "naive_endpoint_certificate":naive,"lean_nonoscillating_certificate":certified,"empirical_extremal_check":extremal,
            "actual_selected_set_stayed":stable,"first_changed_decision":actual_first,
            "exact_prefix_states":prefix,"distance_after_first_changed_update":departure,
            "path_length_formula":"nonoscillating_lean" if q>=0 else "oscillatory_absolute_geometric_sum"}


def check_predictable(fixtures,rows,plan):
    total = plan["horizons"]["asymptotic_fixture"]
    tolerance = plan["thresholds"]["asymptotic_fixture_residual_tolerance"]
    analytic = {r["fixture"]:r for r in rows}
    expected = {
        "monotone_stable": (None,True,True), "monotone_final_step_crossing": (3,False,False),
        "oscillatory_hidden_crossing": (1,False,True), "oscillatory_stable": (None,False,True),
        "oscillatory_crossing_but_old_residual_converges": (1,False,True),"zero_shrink_stable": (None,True,True),
        "endpoint_tie_stable_by_index": (None,False,False),
    }
    extended = {}
    for f in fixtures:
        row = analytic[f.name]
        key = row["first_changed_decision"],row["lean_nonoscillating_certificate"],row["naive_endpoint_certificate"]
        assert key==expected[f.name], (f.name,key)
        actual,routes = direct(f,total,True)
        nominal,_ = direct(f,total,False)
        assert abs(float(f.read@nominal[-1])-f.target)<=tolerance
        final_old_gap = abs(float(f.read@actual[-1])-f.target)
        final_alt_gap = abs(float(f.alternate_read@actual[-1])-f.alternate_target)
        recovered = next((t for t in range(1,total) if routes[t]==routes[0] and routes[t-1]!=routes[0]),None)
        if f.name=="oscillatory_hidden_crossing":
            reported = np.array([row[k] for k in ("initial_gap","first_step_gap","horizon_gap")])
            assert scaled_distance(reported,np.array([1.,-.35,.325]))<=plan["thresholds"]["absolute_plus_relative_scaled_max"]
            assert actual[2,0]==-.75 and nominal[2,0]==.25
            assert recovered is None and final_old_gap>.99 and final_alt_gap<=tolerance
        if f.name=="oscillatory_crossing_but_old_residual_converges":
            assert recovered==4 and final_old_gap<=tolerance
        if f.name in ("monotone_stable","oscillatory_stable","zero_shrink_stable"):
            assert all(route==routes[0] for route in routes) and final_old_gap<=tolerance
        extended[f.name] = {"asymptotic_step":total,"initial_objective_final_absolute_residual":final_old_gap,
                            "alternate_objective_final_absolute_residual":final_alt_gap,
                            "first_return_after_route_change":recovered,"always_initial_selected_set":all(route==routes[0] for route in routes)}
    return extended


def summarize(random_rows):
    diagnostics = {}
    for sign in ("nonnegative","negative"):
        subset = [r for r in random_rows if (r["shrink"]<0)==(sign=="negative")]
        diagnostics[sign] = {"cases":len(subset),"stable_selected_set":sum(r["actual_selected_set_stayed"] for r in subset),
            "nonoscillating_certificate_accepts":sum(r["lean_nonoscillating_certificate"] for r in subset),
            "stable_excluded_by_lean_certificate":sum(r["actual_selected_set_stayed"] and not r["lean_nonoscillating_certificate"] for r in subset),
            "naive_endpoint_false_accepts":sum(r["naive_endpoint_certificate"] and not r["actual_selected_set_stayed"] for r in subset),
            "worst_scaled_errors":{k:max(r["scaled_max_errors"][k] for r in subset) for k in subset[0]["scaled_max_errors"]},
            "minimum_gap_in_random_panel":min(r["minimum_nominal_absolute_gap"] for r in subset),
            "early_departure_norm_min":min(r["distance_after_first_changed_update"] for r in subset if r["distance_after_first_changed_update"] is not None),
            "first_change_age_histogram":dict(sorted(Counter(r["first_changed_decision"] for r in subset if not r["actual_selected_set_stayed"]).items())),
            "extremal_check_correct":sum(r["empirical_extremal_check"]==r["actual_selected_set_stayed"] for r in subset)}
    return diagnostics


def run(args):
    plan_path = Path(__file__).resolve().parent / "protocol.json"
    assert digest(plan_path)==PROTOCOL_SHA
    plan = json.loads(plan_path.read_bytes())
    assert digest(args.repo/PROOF)==plan["fixed_read_lean_sha256"]
    random_picks=[generated(plan,seed,shape,q,i) for seed in plan["seeds"] for shape in plan["width_cases"]
                  for q in range(len(plan["target_shrink"])) for i in range(len(plan["layouts"]))]
    fixtures = predictable(plan)
    pins={f.name:data_digest(f) for f in (*random_picks,*fixtures)}
    assert len(pins)==511 and len(set(pins.values()))==len(pins)
    pool = [r for r in threadpool_info() if r["user_api"]=="blas"]
    assert all(r["num_threads"]==1 for r in pool)
    lock={"protocol_sha256":PROTOCOL_SHA,"runner_sha256":digest(Path(__file__)),"fixture_digests":pins,
          "numpy":np.__version__,"python":platform.python_version(),"blas_threads":[{k:r[k] for k in ("internal_api","version","num_threads")} for r in pool]}
    args.work.mkdir(parents=True,exist_ok=True)
    manifest = args.work/"manifest.json"
    if args.action=="freeze":
        save(manifest,lock)
        return
    assert lock==json.loads(manifest.read_bytes())
    random_rows = [endpoint_test(f,plan) for f in random_picks]
    examples = [endpoint_test(f,plan) for f in fixtures]
    extended = check_predictable(fixtures,examples,plan)
    counts = summarize(random_rows)
    assert [counts[key]["cases"] for key in ("nonnegative","negative")]==[288,216]
    assert all(group["cases"]==group["extremal_check_correct"] for group in counts.values())
    assert counts["nonnegative"]["stable_excluded_by_lean_certificate"]==counts["nonnegative"]["naive_endpoint_false_accepts"]==0
    assert counts["negative"]["stable_excluded_by_lean_certificate"]>0 and counts["negative"]["naive_endpoint_false_accepts"]>0
    save(args.work/"summary.json",{"protocol":plan["protocol"],"manifest_sha256":digest(manifest),"all_fidelity_checks_passed":True,
                                   "generated_panel":counts,"generated_cells":random_rows,"predictable_cells":examples,"extended_predictable":extended})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    options=parser.parse_args()
    if not __debug__:
        parser.error("active assertions are required")
    with threadpool_limits(limits=1,user_api="blas"):
        run(options)
