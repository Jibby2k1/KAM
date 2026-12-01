#!/usr/bin/env python3
"""Verify the generated route certificate without numerical dependencies."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
NAME = "ld-fixed-read-route-numeric-"
RESULT_SHA = "f917aa9608d15924c648902f3d6693233bf7b2a67de4e4d72905718bff0d9637"
GZIP_SHA = "0755bac8d831b6f7f7bf96aa622878e12acf24adfcb6646c03cd463001e356f5"
LOCK_SHA = "4ebdf5393b532d02bd6cfedc6822e5cda7c661fb8db28e26544eee180ce220a0"


def sha(data):
    return sha256(data).hexdigest()


def receipt():
    preamble = (RESULTS / (NAME+"manifest.json")).read_bytes()
    payload = (RESULTS / (NAME+"summary.json.gz")).read_bytes()
    assert sha(preamble)==LOCK_SHA and sha(payload)==GZIP_SHA
    raw = gzip.decompress(payload)
    assert sha(raw)==RESULT_SHA
    return preamble,raw


def verify(lock_bytes,result_bytes):
    lock,result = map(json.loads,(lock_bytes,result_bytes))
    raw_plan = (HERE / "protocol.json").read_bytes()
    plan = json.loads(raw_plan)
    assert lock["protocol_sha256"]==sha(raw_plan)
    assert lock["runner_sha256"]==sha((HERE / "run.py").read_bytes())
    assert plan["fixed_read_lean_sha256"]==sha((HERE.parent / "fixed_read_least_squares/FixedReadLeastSquares.lean").read_bytes())
    assert result["protocol"]==plan["protocol"] and result["manifest_sha256"]==LOCK_SHA and result["all_fidelity_checks_passed"]
    random = result["generated_cells"]
    simple = result["predictable_cells"]
    assert len(random)==504 and len(simple)==7 and {r["fixture"] for r in random+simple}==set(lock["fixture_digests"])
    assert len(set(lock["fixture_digests"].values()))==511
    assert Counter(r["seed"] for r in random)=={s:84 for s in plan["seeds"]}
    assert Counter(r["dimension"] for r in random)=={shape["parameters"]:168 for shape in plan["width_cases"]}
    thresholds=plan["thresholds"]
    for row in random+simple:
        q = row["shrink"]
        assert -1<q<1
        assert abs(q+row["normalized_step"]-1)<1e-12
        assert max(row["scaled_max_errors"].values())<=thresholds["absolute_plus_relative_scaled_max"]
        no_tie = row["minimum_nominal_absolute_gap"] > thresholds["strict_gap_admission_guard"]
        assert no_tie==row["no_near_ties"]
        naive = row["initial_gap"]>0 and row["horizon_gap"]>0
        assert naive==row["naive_endpoint_certificate"]
        sound = q>=0 and naive
        assert sound==row["lean_nonoscillating_certificate"]
        extrema = row["initial_gap"]>0 and (row["first_step_gap"] if q<0 else row["horizon_gap"])>0
        assert extrema==row["empirical_extremal_check"]
        stayed = row["actual_selected_set_stayed"]
        crossing = row["first_changed_decision"]
        assert stayed==(crossing is None)
        assert row["exact_prefix_states"]==(row["horizon"]+1 if stayed else crossing+1)
        if not stayed:
            assert row["distance_after_first_changed_update"]>=thresholds["minimum_observed_state_departure_at_first_changed_update"]
        if no_tie:
            assert extrema==stayed
            if q>=0:
                assert sound==stayed
        else:
            assert row["fixture"]=="endpoint_tie_stable_by_index" and stayed and not sound
    groups = {}
    for sign in ("nonnegative","negative"):
        rows = [r for r in random if (r["shrink"]<0)==(sign=="negative")]
        groups[sign] = {"cases":len(rows),"stayed":sum(r["actual_selected_set_stayed"] for r in rows),
                        "naive_false_accepts":sum(r["naive_endpoint_certificate"] and not r["actual_selected_set_stayed"] for r in rows),
                        "lean_excluded_stable":sum(r["actual_selected_set_stayed"] and not r["lean_nonoscillating_certificate"] for r in rows)}
        archived = result["generated_panel"][sign]
        assert groups[sign]["cases"]==archived["cases"]==archived["extremal_check_correct"]
        assert groups[sign]["stayed"]==archived["stable_selected_set"]
        assert groups[sign]["naive_false_accepts"]==archived["naive_endpoint_false_accepts"]
        assert groups[sign]["lean_excluded_stable"]==archived["stable_excluded_by_lean_certificate"]
    example = result["extended_predictable"]
    assert example["oscillatory_hidden_crossing"]["initial_objective_final_absolute_residual"]==1
    restored = example["oscillatory_crossing_but_old_residual_converges"]
    assert not restored["always_initial_selected_set"] and restored["first_return_after_route_change"]==4
    assert restored["initial_objective_final_absolute_residual"]<=thresholds["asymptotic_fixture_residual_tolerance"]
    return {"verified":True,"summary_sha256":RESULT_SHA,"manifest_sha256":LOCK_SHA,"random_cases":len(random),
            "predictable_cases":len(simple),"classification_groups":groups,"observed_maximum_scaled_error":max(
                max(row["scaled_max_errors"].values()) for row in random+simple)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path,help="compare a fresh runner output directory byte for byte")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    source,data = receipt()
    checked = verify(source,data)
    if args.replay is not None:
        assert (args.replay / "manifest.json").read_bytes()==source
        assert (args.replay / "summary.json").read_bytes()==data
        checked["exact_replay_manifest_and_summary_match"]=True
    print(json.dumps(checked,sort_keys=True,indent=2))
