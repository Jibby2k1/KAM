#!/usr/bin/env python3
"""Validate paired curriculum receipts and compare task-balanced held-out loss."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from kam_extended_acquisition import TASKS

PROTOCOL = "kam-ld11-guided-curriculum-v1"
ARMS = ("K1", "T1")
MODES = ("uniform", "guided", "permuted")
CONTROLS = ("uniform", "permuted")
SEEDS = (1009121, 1009131, 1009153, 1009169, 1009177)
WIDTHS = (48, 80)
TIMES = ("optimizer_seconds", "probe_seconds", "diagnostic_seconds")
BOOTSTRAP_DRAWS = 10000


def load(path):
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def digest_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def counts(rng, size, batch):
    """Each row is the multiplicity vector of an ordinary with-replacement draw."""
    return rng.multinomial(size, np.full(size, 1.0 / size), size=batch)


def crossed_bootstrap(effects, draws, seed):
    """Input shape is contrast by fit seed by task by matched episode."""
    contrasts, nseed, ntask, nepisode = effects.shape
    rng = np.random.default_rng(seed)
    crossed = np.empty((draws, contrasts, ntask))
    episode_only = np.empty_like(crossed)
    for first in range(0, draws, 128):
        last = min(first + 128, draws)
        length = last - first
        fits = counts(rng, nseed, length) / nseed
        for task in range(ntask):
            episodes = counts(rng, nepisode, length) / nepisode
            fit_means = (effects[:, :, task, :] @ episodes.T).transpose(2, 0, 1)
            crossed[first:last, :, task] = (fit_means * fits[:, None, :]).sum(axis=-1)
            episode_only[first:last, :, task] = fit_means.mean(axis=-1)
    return crossed, episode_only


def bootstrap_fixture():
    # Opposite seed effects cancel only when the same seed resample crosses tasks.
    shifts = np.array([-1.0, 0.0, 1.0])
    values = np.empty((1, 3, 2, 4))
    values[0, :, 0, :] = shifts[:, None]
    values[0, :, 1, :] = -shifts[:, None]
    crossed, _ = crossed_bootstrap(values, 64, 203)
    np.testing.assert_allclose(crossed.mean(axis=-1), 0.0, atol=1e-14)
    # Opposite episode values leave variance when tasks draw episodes independently.
    values[0, :, 0, :] = [0.0, 0.0, 4.0, 4.0]
    values[0, :, 1, :] = [0.0, 0.0, -4.0, -4.0]
    crossed, episode = crossed_bootstrap(values, 64, 203)
    assert np.ptp(crossed.mean(axis=-1)) > 0
    np.testing.assert_allclose(crossed, episode, atol=1e-14)


def verify_manifest(lock):
    assert lock["protocol"] == PROTOCOL
    assert tuple(lock["seed_pairs"]) == SEEDS
    assert set(lock["arms"]) == set(ARMS) and len(lock["arms"]) == len(ARMS)
    assert set(lock["modes"]) == set(MODES) and len(lock["modes"]) == len(MODES)
    assert tuple(lock["tasks"]) == tuple(TASKS)
    assert lock["steps"] == 3072 and lock["task_quota"] == 512 and lock["panel_size"] == 1024
    assert lock["steps"] == len(TASKS) * lock["task_quota"]
    assert lock["window_quota_per_task"] == 16
    assert lock["task_quota"] % lock["window_quota_per_task"] == 0
    assert lock["primary_width"] == 80 and lock["min_loss_gain"] == .02 and lock["min_favorable_seeds"] == 4
    if "test_sha256" in lock:
        assert set(lock["test_sha256"]) == set(map(str, WIDTHS))
        for pins in lock["test_sha256"].values():
            assert set(pins) == set(TASKS) and all(digest_string(pin) for pin in pins.values())


def endpoint(row, width, task):
    return row["final"][str(width)][task]


def validate_order(row, lock, context):
    steps, task_quota = lock["steps"], lock["task_quota"]
    per_window = lock["window_quota_per_task"]
    ntasks = len(TASKS)
    raw_order = row["update_order"]
    assert isinstance(raw_order, list) and len(raw_order) == steps, (context, "order length")
    for pair in raw_order:
        assert isinstance(pair, list) and len(pair) == 2, (context, "order shape")
        task, batch = pair
        assert type(task) is int and type(batch) is int, (context, "integer IDs")
        assert 0 <= task < ntasks and 0 <= batch < task_quota, (context, "ID range")
    order = np.asarray(raw_order, dtype="<i4")
    assert sha256(order.tobytes()).hexdigest() == row["order_sha256"], (context, "order digest")
    slot_ids = order[:, 0] * task_quota + order[:, 1]
    assert np.array_equal(np.sort(slot_ids), np.arange(steps)), (context, "global order bijection")
    for first_batch in range(0, task_quota, per_window):
        last_batch = first_batch + per_window
        window = order[first_batch * ntasks:last_batch * ntasks]
        window_ids = np.arange(first_batch, last_batch)
        for task in range(ntasks):
            task_batches = window[window[:, 0] == task, 1]
            assert np.array_equal(np.sort(task_batches), window_ids), (context, "window slice", first_batch, task)
    for task in range(ntasks):
        complete = order[order[:, 0] == task, 1]
        assert np.array_equal(complete, np.arange(task_quota)), (context, "within-task order", task)


def validate_mode(row, lock, context):
    assert row["steps"] == lock["steps"], context
    assert row["coverage"] == dict.fromkeys(TASKS, lock["task_quota"]), context
    assert row["same_multiset"] is True and digest_string(row["order_sha256"]), context
    validate_order(row, lock, context)
    assert all(np.isfinite(row[key]) and row[key] >= 0 for key in TIMES), context
    assert isinstance(row["trace"], (list, dict)), context
    assert set(row["final"]) == set(map(str, WIDTHS)), context
    for width in WIDTHS:
        assert set(row["final"][str(width)]) == set(TASKS), (context, width)
        for task in TASKS:
            loss = np.asarray(endpoint(row, width, task)["normalized_loss"], dtype=np.float64)
            assert loss.shape == (lock["panel_size"],) and np.isfinite(loss).all(), (context, width, task)


def read_runs(work, lock, manifest_sha):
    signatures = {"manifest": manifest_sha}
    rows = {}
    for fit_seed in SEEDS:
        for arm in ARMS:
            path = work / f"ld-guided-{arm}-{fit_seed}.json"
            row, stamp = load(path)
            signatures[path.stem] = stamp
            assert (row["protocol"], row["manifest_sha256"], row["seed"], row["arm"]) == (
                PROTOCOL, manifest_sha, fit_seed, arm), path
            assert isinstance(row["parameter_count"], int) and row["parameter_count"] > 0, path
            assert all(isinstance(row[k], str) and row[k] for k in ("gpu", "torch")), path
            assert set(row["training_sha256"]) == set(TASKS), path
            assert all(digest_string(stamp) for stamp in row["training_sha256"].values()), path
            assert set(row["modes"]) == set(MODES), path
            for mode in MODES:
                validate_mode(row["modes"][mode], lock, (arm, fit_seed, mode))
            rows[arm, fit_seed] = row
        assert rows["K1", fit_seed]["training_sha256"] == rows["T1", fit_seed]["training_sha256"], fit_seed
    assert all(len({rows[arm, seed]["parameter_count"] for seed in SEEDS}) == 1 for arm in ARMS)
    return rows, signatures


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def effect_report(per_seed, crossed, episode_only):
    return {
        "mean_delta": float(per_seed.mean()),
        "seed_deltas": dict(zip(map(str, SEEDS), per_seed.tolist(), strict=True)),
        "favorable_seed_count": int(np.count_nonzero(per_seed < 0)),
        "paired_seed_and_task_episode_interval": interval(crossed),
        "paired_task_episode_interval_given_seeds": interval(episode_only),
    }


def optional_metrics(runs, arm, mode, width, task):
    panels = [endpoint(runs[arm, seed]["modes"][mode], width, task) for seed in SEEDS]
    out = {}
    for metric in ("accuracy", "nmse"):
        if all(metric in panel for panel in panels):
            data = np.asarray([panel[metric] for panel in panels], dtype=np.float64)
            assert data.shape in ((len(SEEDS),), (len(SEEDS), 1024)) and np.isfinite(data).all()
            out[metric] = float(data.mean())
    return out


def summarize_width(runs, width):
    loss = {
        (arm, mode): np.asarray([
            [endpoint(runs[arm, seed]["modes"][mode], width, task)["normalized_loss"] for task in TASKS]
            for seed in SEEDS
        ], dtype=np.float64)
        for arm in ARMS for mode in MODES
    }
    absolute = {
        arm: {mode: {
            "macro_normalized_loss": float(loss[arm, mode].mean()),
            "by_task": {task: {
                "mean_normalized_loss": float(loss[arm, mode][:, i, :].mean()),
                **optional_metrics(runs, arm, mode, width, task),
            } for i, task in enumerate(TASKS)},
        } for mode in MODES}
        for arm in ARMS
    }

    changes = {}
    for control in CONTROLS:
        for arm in ARMS:
            changes[control, arm] = loss[arm, "guided"] - loss[arm, control]
        changes[control, "K1_minus_T1_interaction"] = changes[control, "K1"] - changes[control, "T1"]
    effects = np.stack(list(changes.values()))
    crossed, episode_only = crossed_bootstrap(effects, BOOTSTRAP_DRAWS, 1014373 + width)
    comparisons = {}
    for j, (control, arm) in enumerate(changes):
        per_seed_task = effects[j].mean(axis=-1)
        overall = effect_report(per_seed_task.mean(axis=-1), crossed[:, j, :].mean(axis=-1),
                                episode_only[:, j, :].mean(axis=-1))
        by_task = {
            task: effect_report(per_seed_task[:, i], crossed[:, j, i], episode_only[:, j, i])
            for i, task in enumerate(TASKS)
        }
        comparisons.setdefault(f"guided_minus_{control}", {})[arm] = {
            "macro": overall,
            "by_task": by_task,
            "tasks_with_positive_point_delta": [task for task, item in by_task.items() if item["mean_delta"] > 0],
            "tasks_with_positive_lower_bound": [task for task, item in by_task.items()
                                               if item["paired_seed_and_task_episode_interval"][0] > 0],
        }
    return {"absolute": absolute, "contrasts": comparisons}


def summarize(work, out):
    bootstrap_fixture()
    lock, manifest_sha = load(work / "manifest.json")
    verify_manifest(lock)
    runs, stamps = read_runs(work, lock, manifest_sha)
    widths = {str(width): summarize_width(runs, width) for width in WIDTHS}
    primary = widths[str(lock["primary_width"])]["contrasts"]
    gates = {}
    for control in CONTROLS:
        key = f"guided_minus_{control}"
        effect = primary[key]["K1"]["macro"]
        tests = {
            "minimum_loss_gain": effect["mean_delta"] <= -lock["min_loss_gain"],
            "minimum_favorable_seeds": effect["favorable_seed_count"] >= lock["min_favorable_seeds"],
            "paired_upper_below_zero": effect["paired_seed_and_task_episode_interval"][1] < 0,
        }
        gates[key] = {**tests, "passed": all(tests.values())}

    receipts = {}
    for (arm, seed), row in runs.items():
        receipts[f"{arm}-{seed}"] = {
            **{field: row[field] for field in ("parameter_count", "gpu", "torch", "training_sha256")},
            "modes": {mode: {
                field: rec[field] for field in (*TIMES, "steps", "coverage", "same_multiset", "order_sha256")
            } for mode, rec in row["modes"].items()},
        }
    timing = {
        arm: {mode: {f"median_{key}": float(np.median([runs[arm, seed]["modes"][mode][key] for seed in SEEDS]))
                     for key in TIMES} for mode in MODES}
        for arm in ARMS
    }
    result = {
        "protocol": PROTOCOL + "-summary", "manifest_sha256": manifest_sha, "raw_sha256": stamps,
        "widths": widths, "primary_width": lock["primary_width"],
        "test_panel_sha256": lock.get("test_sha256"),
        "primary": {"contrasts": gates, "passed_both": all(row["passed"] for row in gates.values())},
        "timing": timing, "training_receipts": receipts,
        "coverage_verification": {
            "all_modes_match_locked_update_and_task_quotas": True,
            "all_modes_attest_identical_minibatch_multiset": True,
            "training_content_hashes_match_across_arms_within_seed": True,
            "all_update_orders_are_global_bijections": True,
            "all_window_task_slices_are_exact": True,
            "all_task_batch_indices_are_in_order": True,
            "schedule_digests_recomputed_from_little_endian_int32_orders": True,
            "order_ids_preserved_in_signed_raw_receipts": True,
        },
        "uncertainty": {
            "draws": BOOTSTRAP_DRAWS,
            "estimator": "equal-weight task macro of paired normalized loss differences",
            "pairing": "shared fit resample across tasks and contrasts. Episodes resampled independently "
                       "within each task and shared across fit pairs and contrasts",
            "interpretation": "negative macro loss changes favor guided. Negative interaction favors K1's "
                              "guided gain. Per-task intervals are descriptive and unadjusted.",
        },
    }
    out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.work, args.out)
