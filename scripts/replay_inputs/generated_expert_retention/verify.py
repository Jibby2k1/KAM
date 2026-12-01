#!/usr/bin/env python3
"""Check the retention outcomes and compare an independent fresh replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main(root, first, second):
    plan = read(root / "protocol.json")
    lock, results = read(first / "manifest.json"), read(first / "summary.json")
    assert lock["protocol_sha256"] == digest(root / "protocol.json")
    assert lock["runner_sha256"] == digest(root / "run.py")
    assert results["manifest_sha256"] == digest(first / "manifest.json")
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    parity = read(second / "summary.json")
    assert {k:v for k,v in results.items() if k != "elapsed_seconds"} == {k:v for k,v in parity.items() if k != "elapsed_seconds"}

    rows = results["per_seed"]
    aggregate = results["aggregate"]
    gates = aggregate["registered_gates"]
    assert [row["seed"] for row in rows] == plan["seed"]
    dims = plan["generator"]
    age = str(dims["new_updates"])
    positions = dims["new_updates"] * dims["batch_size"]
    controls = []
    components = {mode: {key:[] for key in ("forgetting_nll","value_shapley_nats","routing_shapley_nats","value_minus_route_nats","interaction_nats")}
                  for mode in ("native", "dense")}
    for row in rows:
        fixed = row["fixed_support"]
        assert fixed["disjoint_old_logits_bitwise_unchanged"]
        assert fixed["exact_new_update_steps"] == dims["new_updates"]
        assert fixed["maximum_training_logit_difference"] == 0
        assert all(stage["disjoint_old"] == fixed["path"]["0"]["disjoint_old"] and stage["shared_new"] == stage["disjoint_new"]
                   for stage in fixed["path"].values())
        assert fixed["path"]["0"]["shared_old"]["nll"] <= .25
        assert fixed["path"][age]["shared_new"]["nll"] <= .50
        controls.append(fixed["path"][age]["shared_old"]["nll"] - fixed["path"][age]["disjoint_old"]["nll"])
        for mode in ("native","dense"):
            model = row[mode]
            assert model["trained_parameter_count"] == dims["supports"] * (dims["query_width"] + dims["classes"])
            for arm, state in model["checkpoints"].items():
                assert state["new_supervised_exposure"] == (0 if arm == "zero_current_gradient" else positions)
                assert state["matched_new_batch_positions"] == positions
                assert state["optimizer_steps"] == dims["new_updates"]
            grid = model["endpoint_swap"]
            (l00,l01),(l10,l11) = grid["nll_swap_grid"]
            recall = model["checkpoints"]["all_learn"]["path"]
            assert recall["0"]["old_test"]["accuracy"] >= .95 and l00 == recall["0"]["old_test"]["nll"] <= .25
            assert recall[age]["new_test"]["accuracy"] >= .95 and recall[age]["new_test"]["nll"] <= .50
            assert l11 == recall[age]["old_test"]["nll"]
            assert abs(grid["membership_path_nats_at_final_values"] + grid["within_membership_reweight_path_nats_at_final_values"] - (l11-l01)) < 1e-12
            interaction = l11-l10-l01+l00
            values = {"forgetting_nll":l11-l00, "interaction_nats":interaction,
                      "value_shapley_nats":l01-l00+interaction/2, "routing_shapley_nats":l10-l00+interaction/2,
                      "value_minus_route_nats":l01-l10}
            for key,value in values.items():
                assert abs(grid[key]-value) < 1e-12
                components[mode][key].append(value)
            if mode == "dense":
                assert grid["support_membership_change_fraction"] == 0
                assert abs(grid["membership_path_nats_at_final_values"]) < 1e-12

    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(0,len(rows),(plan["bootstrap_draws"],len(rows)))

    def verify_interval(xs, recorded):
        data = np.asarray(xs)
        assert np.max(np.abs(np.asarray(recorded["paired_seed_values"])-data)) < 1e-12
        assert abs(float(data.mean())-recorded["mean"]) < 1e-12
        assert np.max(np.abs(np.asarray(recorded["interval_95_paired_seed"])-np.quantile(data[draws].mean(axis=-1), [.025,.975]))) < 1e-12

    verify_interval(controls,aggregate["fixed_support_control"])
    for mode, group in components.items():
        for key, values in group.items():
            verify_interval(values,aggregate["endpoint_swaps"][mode][key])
    assert gates == {"acquisition_gate":True,"fixed_acquisition_checks_passed":6,"fixed_support_positive_control":True,
                     "native_dominant_component":"undetermined","new_acquisition_checks_passed":12,"old_acquisition_checks_passed":12}
    assert min(controls)>0 and aggregate["fixed_support_control"]["mean"] >= .20
    assert aggregate["fixed_support_control"]["interval_95_paired_seed"][0] > 0
    assert abs(aggregate["endpoint_swaps"]["native"]["value_minus_route_nats"]["mean"]) < .10
    return {"verified":True,"model_generator_seed_pairs":len(rows),"exact_fixed_control_updates":len(rows)*dims["new_updates"],
            "independent_replay_matches_except_wall_time":True,"manifest_sha256":results["manifest_sha256"],
            "original_summary_sha256":digest(first / "summary.json"),"replay_summary_sha256":digest(second / "summary.json"),
            "registered_gates":gates}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--replay",type=Path,required=True)
    options=parser.parse_args()
    print(json.dumps(main(options.root, options.original, options.replay),indent=2,sort_keys=True))
