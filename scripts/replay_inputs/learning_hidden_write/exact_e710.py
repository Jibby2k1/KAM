#!/usr/bin/env python3
"""Exact gradient dynamics and rigorous finite held score/write checks for E710."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


LOCK = "4b7c4be567a84b9d2cce23550cd751be37f10b420661aa255ef895bdf7c50e37"
A = 32
RIDGE = Q(1,2)
RATE = Q(1,2)
AGE = (0,1,2,4,8,16,32)
ARMS = {"default": None, "task_crossing": 0, "nuisance_crossing": 1}
LOSSES = {"unit_hinge": Q(1), "half_hinge": Q(1,2), "logistic": None}
LEVELS = tuple(Q(i,8) for i in (-7,-5,-3,-1,1,3,5,7))
WORLDS = tuple(product(LEVELS,repeat=2))
READ_SHIFTS = (Q(-1,2), Q(), Q(1,2))
GRID = 2**48


@dataclass(frozen=True)
class Pair:
    axis: int
    x: int
    y: int
    x_base: int
    y_base: int

    def margin(self, theta, label):
        return label*(self.x_base + theta[self.axis] - self.y_base)


def pairings(crossed):
    out = []
    for axis in (0,1):
        chosen = (1,0) if crossed == axis else (0,1)
        out.extend(Pair(axis,i,j,(A,-A)[i],(-A,A)[j]) for i,j in enumerate(chosen))
    return tuple(out)


def sign(value):
    return (value > 0)-(value < 0)


def observed_signs(tape, teacher):
    labels = tuple(sign(row.margin(teacher,1)) for row in tape)
    assert 0 not in labels
    return labels


def key_inventory(tape):
    return Counter((row.axis, group, key, base, loading)
                   for row in tape
                   for group,key,base,loading in (
                       ("X", row.x, row.x_base, row.axis), ("Y", row.y, row.y_base, None)))


def hinge_step(state,tape,labels,margin):
    risk_gradient = [RIDGE*x for x in state]
    for row,label in zip(tape,labels,strict=True):
        residual = max(Q(),margin-row.margin(state,label))
        risk_gradient[row.axis] -= label*residual/len(tape)
    return tuple(x-RATE*g for x,g in zip(state,risk_gradient,strict=True))


def hinge_loss(state,tape,labels,margin):
    residual = tuple(max(Q(),margin-key.margin(state,label)) for key,label in zip(tape,labels,strict=True))
    return (sum(x*x for x in residual)/(2*len(tape)) + RIDGE*sum(x*x for x in state)/2,
            sum(x == 0 for x in residual))


def hinge_track(tape,teacher,axis,m):
    labels = observed_signs(tape,teacher)
    state = (Q(),Q())
    path = {0:state}
    optimum = tuple(sign(teacher[i])*m/2 if i == axis else Q() for i in (0,1))
    for k in range(1,AGE[-1]+1):
        state = hinge_step(state,tape,labels,m)
        expected = tuple(v*(1-Q(1,2)**k) for v in optimum)
        assert state == expected
        if k in AGE:
            path[k] = state
    assert hinge_step(optimum,tape,labels,m) == optimum
    path["limit"] = optimum
    return path


def outward_floor(x):
    return Q((x*GRID).__floor__(),GRID)


def outward_ceil(x):
    return Q((x*GRID).__ceil__(),GRID)


def exp_exact_bound(x):
    assert abs(x) <= 2
    total = part = Q(1)
    for k in range(1,25):
        part *= x/k
        total += part
    # Taylor's remainder and e^abs(x) < 9 on [-2,2].
    remainder = 9*abs(part*x/25)
    assert total-remainder > 0
    return total-remainder,total+remainder


@cache
def probability_bounds(x):
    a,b = exp_exact_bound(x)
    return outward_floor(a/(1+a)),outward_ceil(b/(1+b))


def logistic_map(x):
    a,b = probability_bounds(-x)
    return outward_floor(3*x/4+a/4),outward_ceil(3*x/4+b/4)


def logistic_limit():
    a,b = Q(0),Q(1,2)
    for _ in range(48):
        midpoint = (a+b)/2
        lo,hi = exp_exact_bound(midpoint)
        if midpoint < 1/(1+hi):
            a = midpoint
        elif midpoint > 1/(1+lo):
            b = midpoint
        else:
            break
    return outward_floor(a),outward_ceil(b)


def cert_logistic_track():
    a = b = Q()
    out = {0:(a,b)}
    for j in range(1,AGE[-1]+1):
        a,b = logistic_map(a)[0],logistic_map(b)[1]
        assert 0 < a <= b < Q(1,2)
        if j in AGE:
            out[j] = a,b
    out["limit"] = logistic_limit()
    assert 0 < out["limit"][0] < out["limit"][1] < Q(1,2)
    return out


def intervalize(state):
    return tuple((x,x) for x in state)


def coordinate_state(interval,teacher,axis):
    if axis is None:
        return ((Q(),Q()),(Q(),Q()))
    lo,hi = interval
    value = (lo,hi) if teacher[axis] > 0 else (-hi,-lo)
    return tuple(value if i == axis else (Q(),Q()) for i in (0,1))


def interval_square(lo,hi):
    assert lo <= hi
    return (min(lo*lo,hi*hi) if lo*hi > 0 else Q()),max(lo*lo,hi*hi)


def add_intervals(left,right):
    return left[0]+right[0],left[1]+right[1]


def selected_strength(state,row,label):
    lo,hi=state[row.axis]
    vals = [label*(row.x_base + v - row.y_base) for v in (lo,hi)]
    return min(vals),max(vals)


def probability_error(interval,truth,base):
    lo,hi = interval
    truthlo,truthhi = probability_bounds(base+truth)
    p_lo = probability_bounds(base+lo)[0]
    p_hi = probability_bounds(base+hi)[1]
    return interval_square(p_lo-truthhi,p_hi-truthlo)


def information_floor(tape):
    classes = defaultdict(list)
    for teacher in WORLDS:
        classes[observed_signs(tape,teacher)].append(teacher)
    axis_risk = [Q(),Q()]
    for bucket in classes.values():
        for i in (0,1):
            average = sum(theta[i] for theta in bucket)/len(bucket)
            axis_risk[i] += sum((theta[i]-average)**2 for theta in bucket)/len(WORLDS)
    return {"identifiable_sign_patterns": len(classes), "task_mse_floor": axis_risk[0],
            "nuisance_mse_floor": axis_risk[1]}


def readout_brief(tape, states, loss):
    used = len(WORLDS)
    logit_sums = [(Q(),Q()),(Q(),Q())]
    probabilities = [{str(base):(Q(),Q()) for base in READ_SHIFTS} for _ in (0,1)]
    strict = 0
    ties = 0
    high_gap = 0
    norm_square = (Q(),Q())
    loss_total = Q()
    hinge_saturated = 0
    for teacher,state in states:
        labels = observed_signs(tape,teacher)
        for row,label in zip(tape,labels,strict=True):
            lo,hi = selected_strength(state,row,label)
            if lo > 0:
                strict += 1
            elif lo == hi == 0:
                ties += 1
            else:
                assert hi < 0, "uncertified strict training comparison"
        if loss is not None:
            assert all(a == b for a,b in state)
            empirical,zero = hinge_loss(tuple(a for a,_ in state),tape,labels,loss)
            loss_total += empirical
            hinge_saturated += zero
        for axis,(lower,upper) in enumerate(state):
            truth = teacher[axis]
            assert upper - 2 < 0 and truth - 2 < 0
            high_gap += 1
            norm_square = add_intervals(norm_square,interval_square(lower,upper))
            logit_sums[axis] = add_intervals(logit_sums[axis],interval_square(lower-truth,upper-truth))
            for base in READ_SHIFTS:
                old = probabilities[axis][str(base)]
                probabilities[axis][str(base)] = add_intervals(old,probability_error(state[axis],truth,base))
    return {
        "strict_training_signs": strict, "training_ties": ties,
        "rank_invariant_held_predictions": high_gap,
        "total_training_comparisons": used*len(tape),
        "mean_squared_parameter_norm": tuple(x/used for x in norm_square),
        "exact_hinge_plus_ridge_objective_mean": loss_total/used if loss is not None else None,
        "hinge_saturated_comparisons": hinge_saturated if loss is not None else None,
        "held": {
            axis: {"score_mse": tuple(x/used for x in logit_sums[i]),
                   "write_mse": {base:tuple(x/used for x in bound) for base,bound in probabilities[i].items()}}
            for i,axis in ((0,"task"),(1,"nuisance"))
        },
    }


def main():
    assert sha256((Path(__file__).resolve().parent/"PROSPECTIVE_E710.md").read_bytes()).hexdigest() == LOCK
    assert len(WORLDS) == len(set(WORLDS)) == 64
    tapes = {arm:pairings(axis) for arm,axis in ARMS.items()}
    observed = key_inventory(tapes["default"])
    assert len(observed) == 8 and set(observed.values()) == {1}
    assert all(key_inventory(tape) == observed for tape in tapes.values())
    assert all(sum(row.x != row.y for row in tape) == (0 if name == "default" else 2)
               for name,tape in tapes.items())
    floors = {arm:information_floor(tape) for arm,tape in tapes.items()}
    smooth = cert_logistic_track()
    curves = {}
    for loss,margin in LOSSES.items():
        curves[loss] = {}
        replay = {}
        for arm,axis in ARMS.items():
            per_world = []
            if margin is None:
                per_world = [(teacher,{age:coordinate_state(bound,teacher,axis) for age,bound in smooth.items()})
                             for teacher in WORLDS]
            else:
                for teacher in WORLDS:
                    path = hinge_track(tapes[arm],teacher,axis,margin)
                    per_world.append((teacher,{age:intervalize(state) for age,state in path.items()}))
            replay[arm] = per_world
            curves[loss][arm] = {str(age):readout_brief(tapes[arm],[(theta,track[age]) for theta,track in per_world],margin)
                                 for age in (*AGE,"limit")}
        for active1,active2 in zip(replay["task_crossing"],replay["nuisance_crossing"],strict=True):
            assert active1[0] == active2[0]
            for age in (*AGE,"limit"):
                for p in (0,1):
                    l,r = active1[1][age][p],active2[1][age][1-p]
                    assert interval_square(*l) == interval_square(*r)
        for age in (*AGE,"limit"):
            subset = [curves[loss][arm][str(age)] for arm in ("task_crossing","nuisance_crossing")]
            assert subset[0]["strict_training_signs"] == subset[1]["strict_training_signs"]
            assert subset[0]["mean_squared_parameter_norm"] == subset[1]["mean_squared_parameter_norm"]
            assert subset[0]["exact_hinge_plus_ridge_objective_mean"] == subset[1]["exact_hinge_plus_ridge_objective_mean"]
    contrast={}
    for age in ("32","limit"):
        tasks=curves["unit_hinge"]
        a=tasks["task_crossing"][age]["held"]["task"]["score_mse"][0]
        b=tasks["nuisance_crossing"][age]["held"]["task"]["score_mse"][0]
        contrast[age]=b-a
    return {
        "study":"kam-e710-learning-hidden-write-v1","prospective_sha256":LOCK,
        "audit":{
            "worlds":len(WORLDS),"training_comparisons_per_world_arm":len(tapes["default"]),
            "key_appearances_per_world_arm":len(observed),"same_public_score_geometry":True,
            "both_active_arms_cross_exactly_one_gadget":True,"no_readout_or_hidden_state_in_training":True,
            "active_parameter_norms_match_in_every_world_at_every_registered_age":True,
            "active_training_rank_counts_match_at_every_registered_age":True},
        "information_floor":floors,"registered_ages":[*AGE,"limit"],
        "smooth_positive_coordinate_by_age":{str(k):v for k,v in smooth.items()},
        "task_crossing_minus_nuisance_control_mse_reduction":contrast,
        "scope":"generated_fixed_feature_gradient_dynamics_and_same_world_new_held_write",
        "curves":curves,
    }


def emit(v):
    if isinstance(v,Q):
        return str(v)
    raise TypeError(type(v).__name__)


if __name__ == "__main__":
    print(json.dumps(main(),sort_keys=True,separators=(",",":"),default=emit))
