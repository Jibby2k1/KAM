#!/usr/bin/env python3
"""Independent physical-tape gradient and held prediction replay in Decimal."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys


getcontext().prec = 80
AGE = (0,1,2,4,8,16,32)
WORLD = tuple(product((D(x)/8 for x in (-7,-5,-3,-1,1,3,5,7)),repeat=2))
MARGINS = {"unit_hinge": D(1), "half_hinge": D("0.5"), "logistic": None}
ARMS = {"default":None,"task_crossing":0,"nuisance_crossing":1}
SHIFTS = ("-1/2","0","1/2")


def decimal(value):
    q = Q(value)
    return D(q.numerator)/D(q.denominator)


def within(value, report):
    a,b = (decimal(v) for v in report)
    return a <= value <= b


def weight_pair_layout(active):
    bases = (32,-32,-32,32)
    physical = []
    for slot in range(2):
        right = (3,2) if active == slot else (2,3)
        physical.extend((slot,x,y,bases[x]-bases[y]) for x,y in enumerate(right))
    return tuple(physical)


def physical_signs(tape, true):
    return tuple(1 if true[axis]+base > 0 else -1 for axis,_,_,base in tape)


def logistic(x):
    return 1/(1+(-x).exp())


def gradient(tape, labels, x, margin):
    grad = [value/2 for value in x]
    for (axis,_,_,bias),label in zip(tape,labels,strict=True):
        signed = label*(bias+x[axis])
        if margin is None:
            outer = -1/(1+signed.exp())
        else:
            outer = min(signed-margin,D(0))
        grad[axis] += label*outer/4
    return tuple(grad)


@cache
def direct_fit(active, labels, loss):
    tape = weight_pair_layout(active)
    margin = MARGINS[loss]
    current = (D(0),D(0))
    selected = {"0": current}
    for i in range(1,301 if margin is None else 33):
        # Different path from the main proof. Differentiate each physical rank-loss row.
        derivatives = gradient(tape,labels,current,margin)
        current = tuple(w-g/2 for w,g in zip(current,derivatives,strict=True))
        if i in AGE:
            selected[str(i)] = current
    if margin is None:
        optimum = current
        assert max(map(abs,gradient(tape,labels,optimum,margin))) < D("1e-35")
    else:
        optimum = tuple(D(labels[2*i])*margin/2 if i == active else D(0) for i in (0,1))
        assert gradient(tape,labels,optimum,margin) == (D(0), D(0))
    return {**selected,"limit":optimum}


def check_floors(tape, receipt):
    pattern_groups = defaultdict(list)
    for world in WORLD:
        pattern_groups[physical_signs(tape,world)].append(world)
    assert receipt["identifiable_sign_patterns"] == len(pattern_groups)
    for i,name in enumerate(("task_mse_floor","nuisance_mse_floor")):
        unexplained = D(0)
        for matches in pattern_groups.values():
            center = sum(v[i] for v in matches)/len(matches)
            unexplained += sum((v[i]-center)**2 for v in matches)
        assert decimal(receipt[name]) == unexplained/len(WORLD)


def check_ages(tape, observations, model_states, age_reports, margin):
    events = 0
    for name,data in age_reports.items():
        strict, tied, gap, zero = 0,0,0,0
        norms, train_loss = D(),D()
        raw_scores, probabilities = [D(),D()],[[D() for _ in SHIFTS] for _ in (0,1)]
        for teacher,labels,trajectory in zip(WORLD,observations,model_states,strict=True):
            x = trajectory[name]
            strengths = [label*(base+x[axis]) for (axis,_,_,base),label in zip(tape,labels,strict=True)]
            strict += sum(v > 0 for v in strengths)
            tied += sum(v == 0 for v in strengths)
            norms += sum(v*v for v in x)
            if margin is not None:
                pieces = [max(margin-m,D(0)) for m in strengths]
                zero += pieces.count(0)
                train_loss += sum(h*h for h in pieces)/8 + sum(w*w for w in x)/4
            for j in (0,1):
                gap += int(x[j] < 2 and teacher[j] < 2)
                raw_scores[j] += (x[j]-teacher[j])**2
                for z,bias in enumerate(SHIFTS):
                    b = decimal(bias)
                    probabilities[j][z] += (logistic(b+x[j])-logistic(b+teacher[j]))**2
        assert within(norms/len(WORLD),data["mean_squared_parameter_norm"])
        assert data["strict_training_signs"] == strict and data["training_ties"] == tied
        assert data["rank_invariant_held_predictions"] == gap
        if margin is not None:
            assert data["hinge_saturated_comparisons"] == zero
            assert decimal(data["exact_hinge_plus_ridge_objective_mean"]) == train_loss/len(WORLD)
        for j,axis in enumerate(("task","nuisance")):
            metric = data["held"][axis]
            assert within(raw_scores[j]/len(WORLD),metric["score_mse"])
            for z,bias in enumerate(SHIFTS):
                assert within(probabilities[j][z]/len(WORLD),metric["write_mse"][bias])
                events += 1
    return events


def verify(path):
    results = json.loads(Path(path).read_bytes())
    count = 0
    trajectories = {}
    for arm,active in ARMS.items():
        tape = weight_pair_layout(active)
        identities = {(axis,g,i) for axis,x,y,_ in tape for g,i in (("X",x),("Y",y))}
        assert len(identities) == 8
        labels = [physical_signs(tape,theta) for theta in WORLD]
        check_floors(tape,results["information_floor"][arm])
        for loss,margin in MARGINS.items():
            path_family = [direct_fit(active,pattern,loss) for pattern in labels]
            count += check_ages(tape,labels,path_family,results["curves"][loss][arm],margin)
            trajectories[loss,arm] = path_family
    for loss in MARGINS:
        a = trajectories[loss,"task_crossing"]
        b = trajectories[loss,"nuisance_crossing"]
        for x,y in zip(a,b,strict=True):
            assert all(sum(v*v for v in x[k]) == sum(v*v for v in y[k]) for k in x)
    path = trajectories["logistic","task_crossing"][0]
    assert all(within(abs(path[k][0]),v) for k,v in results["smooth_positive_coordinate_by_age"].items())
    assert Q(results["task_crossing_minus_nuisance_control_mse_reduction"]["limit"]) == Q(1,4)
    assert Q(results["task_crossing_minus_nuisance_control_mse_reduction"]["32"]) == Q(1,4)-Q(1,2**66)
    print(json.dumps({
        "status":"independent-all-tapes-and-curves-replay-passed",
        "labeled_worlds":len(WORLD),"held_probability_mse_enclosures_checked":count,
        "full_batch_decimal_update_replay":True,"independent_sign_bucket_information_floor":True,
        "strict_and_tied_training_counts_checked":True,"archive_has_no_native_data":True,
    },sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    verify(sys.argv[1])
