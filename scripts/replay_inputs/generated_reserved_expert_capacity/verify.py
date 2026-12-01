#!/usr/bin/env python3
"""Independently verify paired retention, selector, capacity and replay checks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(root, original, replay):
    plan = read(root / "protocol.json")
    manifest = read(original / "manifest.json")
    assert manifest["protocol_sha256"] == sha(root / "protocol.json")
    assert manifest["runner_sha256"] == sha(root / "run.py")
    assert (original / "manifest.json").read_bytes() == (replay / "manifest.json").read_bytes()
    result = read(original / "summary.json")
    copy = read(replay / "summary.json")
    assert result["manifest_sha256"] == sha(original / "manifest.json")
    assert {k:v for k,v in result.items() if k != "elapsed_seconds"} == {k:v for k,v in copy.items() if k != "elapsed_seconds"}

    stages = plan["generator"]["old_updates"], plan["generator"]["new_updates"]
    end = str(stages[1])
    outcomes = result["per_seed"]
    assert [i["seed"] for i in outcomes] == plan["seed"]
    with_decay, no_decay, selectors, near = [], [], [], []
    exact, masked, masked_no_decay, full = "reserved_exact", "reserved_grad_mask", "reserved_grad_mask_no_old_decay", "reserved_full_read_exact"
    for item in outcomes:
        assert item["new_fit_value_key_gradient_and_adam_bitwise_parity_steps"] == stages[1]
        arms = item["arms"]
        assert all(row["stored_bank_parameters"] == 512 and row["total_value_rows"] == 32 and row["shared_selector_parameters"] == 6 for row in arms.values())
        assert all(row["unused_union_rows"] == 0 for row in arms.values())
        for name, row in arms.items():
            usage_a, usage_b = row["old_bank_usage"], row["new_bank_usage"]
            assert (usage_a["samples"],usage_b["samples"]) == tuple(k*plan["generator"]["batch_size"] for k in stages)
            if name == "open_full_read":
                assert row["active_read_width"] == 32 and usage_a["never_selected_rows"] == usage_b["never_selected_rows"] == 0
                continue
            assert row["initial_B_rows_cold"] and row["old_key_and_adam_state_bitwise_equal"]
            assert usage_a["never_selected_rows"] == usage_b["never_selected_rows"] == 16
            assert usage_a["second_half_selected_rows"] == usage_b["first_half_selected_rows"] == 0
            assert row["active_read_width"] == (16 if name == full else 4)
            assert row["old_value_and_adam_state_bitwise_equal"] == (name in (exact,full))
            assert row["old_value_adam_step_before_after"] == [stages[0],stages[0] if name in (exact,full) else sum(stages)]
            if name in (exact,full):
                for phase in ("old_seen","old_unseen_cross","old_near_cancel"):
                    paths = row["learning_path"]
                    assert all(age[phase]["oracle"] == paths["0"][phase]["oracle"] for age in paths.values())
        path0, path1, path2 = (arms[name]["learning_path"] for name in (exact,masked,masked_no_decay))
        for age in path0:
            for tag in ("new_seen","new_unseen_cross","new_near_cancel"):
                assert path0[age][tag]["oracle"] == path1[age][tag]["oracle"] == path2[age][tag]["oracle"]
        def old_drifts(path):
            return path[end]["old_seen"]["oracle"]["nll"]-path["0"]["old_seen"]["oracle"]["nll"]
        assert old_drifts(path0)==0 and arms[masked_no_decay]["old_value_relative_l2_motion"]>0
        with_decay.append(old_drifts(path1)); no_decay.append(old_drifts(path2))
        selector = item["selector"]
        for values in selector.values():
            assert values["chosen_0"]+values["chosen_1"]==values["n"]==plan["generator"]["heldout_rows_per_cell"]
            assert values["owner_accuracy"]==values[f"chosen_{values['truth']}"]/values["n"]
        selectors.append((selector["old_unseen_cross"]["owner_accuracy"]+selector["new_unseen_cross"]["owner_accuracy"])/2)
        near.append((selector["old_near_cancel"]["owner_accuracy"]+selector["new_near_cancel"]["owner_accuracy"])/2)

    rng = np.random.default_rng(plan["bootstrap_seed"])
    samples = rng.integers(0,len(outcomes),(plan["bootstrap_draws"],len(outcomes)))

    def confirm(values, summary):
        v = np.asarray(values)
        assert list(values)==summary["per_seed"] and float(v.mean())==summary["mean"]
        assert summary["interval95"]==np.quantile(v[samples].mean(-1),[.025,.975]).tolist()
        assert summary["positive_seeds"]==sum(v>0)

    aggregate = result["aggregate"]
    confirm(with_decay,aggregate["paired_gradient_mask_minus_exact_old_loss"])
    confirm(no_decay,aggregate["paired_no_old_decay_mask_minus_exact_old_loss"])
    confirm([a-b for a,b in zip(with_decay,no_decay,strict=True)],aggregate["paired_full_decay_minus_no_old_decay_old_loss"])
    confirm(selectors,aggregate["selector_owner_accuracy"]["unseen_cross"])
    confirm(near,aggregate["selector_owner_accuracy"]["near_cancel"])
    assert min(with_decay)>0 and np.mean(with_decay)>=.0005 and max(no_decay)<0
    assert aggregate["gates"]=={"practical_exact_freeze_retention":True,"seen_acquisition":True,"seen_acquisition_checks_passed":36,
                              "seen_acquisition_total":36,"unseen_selector":True}
    return {"all_registered_gates":aggregate["gates"],"independent_replay_matches_except_elapsed_seconds":True,
            "paired_seeds":len(outcomes),"exact_new_update_matches":len(outcomes)*stages[1],"original_summary_sha256":sha(original / "summary.json"),
            "replay_summary_sha256":sha(replay / "summary.json"),"manifest_sha256":sha(original / "manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--replay",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    print(json.dumps(verify(args.root,args.original,args.replay),indent=2,sort_keys=True))
