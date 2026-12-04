"""Fit and evaluate the frozen matched even-component amplitude experiment."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run as prior


STUDY = "kam-query-curvature-amplitude-v1"
PROTOCOL_COMMIT = "2d51c68e"
PROTOCOL_SHA = "28aa205b610ad599fbc1f19469b39238620847a05b14b34e02f14205149ed23c"
PRIOR_RUN_SHA = "d3c1eda1e3850e0929cbdc8c5b3877964ea4c944c2a6d016e2cf9def3b58284a"
SEEDS = (912011, 912023, 912029, 912037, 912049, 912053, 912061, 912067, 912079, 912083, 912091, 912103)
ARMS = {"silu": ("silu", 1.), "silu_double": ("silu", 2.),
        "quadratic": ("quadratic", 1.), "quadratic_half": ("quadratic", .5)}
CONTRASTS = {"amplified_minus_original_silu": ("silu_double", "silu"),
             "original_minus_attenuated_quadratic": ("quadratic", "quadratic_half")}
HELD_ROLES = ("held", "held_double_nuisance")
DRAWS, DRAW_SEED = 20_000, 912137
TARGET, MIN_SEEDS = .02, 9
LOCK = "gain-development-locked.json"


class GainHead(prior.QueryHead):
    def parts(self, inputs, mode):
        activation, gain = ARMS[mode]
        odd, even = super().parts(inputs, activation)
        return odd, gain * even


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_protocol():
    require(prior.digest(Path(__file__).with_name("GAIN_PROTOCOL.md")) == PROTOCOL_SHA
            and prior.digest(Path(prior.__file__)) == PRIOR_RUN_SHA and not set(SEEDS).intersection(prior.SEEDS),
            "Gain experiment requires the exact committed protocol, original generator and fresh seeds")


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def init_worker():
    torch.set_num_threads(1)


def grouped_tasks(function, arguments, workers):
    if workers == 1:
        return list(map(function, arguments))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        return list(pool.map(function, arguments))


def fit_seed(task):
    root, seed = task
    basis, initial = prior.basis_and_start(seed)
    lanes = {}
    with patch.object(prior, "QueryHead", GainHead):
        order_pin = None
        for lane in prior.LANES:
            train, development = (prior.panel(seed, basis, role, lane) for role in ("fit", "development"))
            order, pin = prior.fit_order(seed, len(train.query))
            require(order_pin is None or pin == order_pin, "the paired input order differs by lane")
            order_pin = pin
            lanes[lane] = {mode: prior.fit(root, seed, lane, mode, initial, train, development, order) for mode in ARMS}
            age_zero = [trace["0"] for trace in lanes[lane].values()]
            require(all(entry == age_zero[0] for entry in age_zero[1:])
                    and age_zero[0]["fit"]["mean_gold_margin"] == 0., "the matched zero initialization differs")
    return seed, order_pin, lanes


def fit_stage(checkpoints, workers):
    verify_protocol()
    composition_roles = prior.role_audit()
    checkpoints.mkdir(mode=0o700)
    tasks = ((checkpoints, seed) for seed in SEEDS)
    results = grouped_tasks(fit_seed, tasks, workers)
    data = {"study": STUDY, "stage": "fit_and_development_only", "protocol_sha256": PROTOCOL_SHA,
            "original_run_source_sha256": PRIOR_RUN_SHA, "implementation_sha256": prior.digest(Path(__file__)),
            "seeds": list(SEEDS), "ages": list(prior.AGES),
            "development_lock_schema": 1, "role_compositions": composition_roles,
            "training_order_sha256_by_seed": {str(seed): order_pin for seed, order_pin, _ in results},
            "by_seed": {str(seed): stats for seed, _, stats in results}}
    write(checkpoints / LOCK, data)
    return prior.digest(checkpoints / LOCK)


def open_lock(checkpoints, pin):
    verify_protocol()
    lock = checkpoints / LOCK
    require(prior.digest(lock) == pin, "Held scoring requires the independently committed fit/development lock")
    data = json.loads(lock.read_text())
    require(data["study"] == STUDY and data["stage"] == "fit_and_development_only"
            and data["protocol_sha256"] == PROTOCOL_SHA and data["original_run_source_sha256"] == PRIOR_RUN_SHA
            and data["implementation_sha256"] == prior.digest(Path(__file__))
            and tuple(data["seeds"]) == SEEDS and tuple(data["ages"]) == prior.AGES
            and set(data["by_seed"]) == set(map(str, SEEDS)) and data["role_compositions"] == prior.role_audit(),
            "Changed or incomplete fit/development seal")
    for seed in SEEDS:
        lanes = data["by_seed"][str(seed)]
        require(set(lanes) == set(prior.LANES), "missing matched placement")
        for lane, arms in lanes.items():
            require(set(arms) == set(ARMS), "missing matched amplitude arm")
            for mode, trace in arms.items():
                require(set(trace) == set(map(str, prior.AGES)), "checkpoint ages changed")
                for age, entry in trace.items():
                    path = checkpoints / str(seed) / lane / mode / f"age-{age}.pt"
                    require(set(entry) == {"weights_sha256", "fit", "development"}
                            and prior.digest(path) == entry["weights_sha256"], "checkpoint or closed fit record changed")
    return data


def score_seed(task):
    root, seed, result = task
    basis, initial = prior.basis_and_start(seed)
    with patch.object(prior, "QueryHead", GainHead):
        for lane in prior.LANES:
            panels = {role: prior.panel(seed, basis, role, lane) for role in HELD_ROLES}
            for mode in ARMS:
                prior.held_scores(root, seed, lane, mode, result[lane][mode], panels, initial)
    return seed, result


def summarize_fits(records):
    summary = {}
    metrics = ("strict_quartet_accuracy", "mean_gold_margin", "nll", "odd_only_strict_accuracy")
    for lane in prior.LANES:
        summary[lane] = {}
        for arm in ARMS:
            fits = [records[str(seed)][lane][arm] for seed in SEEDS]
            summary[lane][arm] = {"sustained_development_90_percent_age_by_seed": [prior.acquisition(fit) for fit in fits]}
            for role in HELD_ROLES:
                final = [fit[str(prior.AGES[-1])][role] for fit in fits]
                summary[lane][arm][role] = {
                    "strict_log_update_auc_by_seed": [prior.area(fit, role) for fit in fits],
                    **{f"terminal_{name}_by_seed": [score[name] for score in final] for name in metrics},
                }
    return summary


def pointwise(delta, draws):
    mean = float(np.mean(delta))
    centered = delta[draws].mean(axis=1) - mean
    return {"mean": mean, "by_seed": delta.tolist(), "positive_seed_count": int((delta > 0).sum()),
            "paired_pointwise_95_interval": (mean + np.quantile(centered, (.025, .975))).tolist()}, centered


def compare(summary):
    draws = np.random.default_rng(DRAW_SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    deltas = {lane: {} for lane in prior.LANES}
    stats = {lane: {} for lane in (*prior.LANES, "colocated_minus_split")}
    primary_centered = []
    for lane in prior.LANES:
        for name, (target, control) in CONTRASTS.items():
            delta = np.subtract(summary[lane][target]["held"]["strict_log_update_auc_by_seed"],
                                summary[lane][control]["held"]["strict_log_update_auc_by_seed"])
            deltas[lane][name] = delta
            result, centered = pointwise(delta, draws)
            stats[lane][name] = result
            if lane == "colocated":
                primary_centered.append(centered)
    half_width = float(np.quantile(np.abs(primary_centered).max(axis=0), .95))
    for name in CONTRASTS:
        stats["colocated_minus_split"][name] = pointwise(deltas["colocated"][name] - deltas["split"][name], draws)[0]
        primary = stats["colocated"][name]
        mean = primary["mean"]
        primary["paired_simultaneous_95_interval"] = [mean - half_width, mean + half_width]
        primary["passes_primary"] = bool(mean >= TARGET and mean - half_width > 0
                                         and primary["positive_seed_count"] >= MIN_SEEDS)
    return stats, half_width, all(row["passes_primary"] for row in stats["colocated"].values())


def held_stage(checkpoints, pin, output, workers):
    require(not output.exists(), "Held result already exists")
    locked = open_lock(checkpoints, pin)
    tasks = ((checkpoints, seed, locked["by_seed"][str(seed)]) for seed in SEEDS)
    records = {str(seed): stats for seed, stats in grouped_tasks(score_seed, tasks, workers)}
    summary = summarize_fits(records)
    contrasts, half_width, passes = compare(summary)
    require(prior.digest(checkpoints / LOCK) == pin, "Held scoring changed the committed fit/development bytes")
    result = {"study": STUDY, "protocol_commit": PROTOCOL_COMMIT, "protocol_sha256": PROTOCOL_SHA,
              "original_run_source_sha256": PRIOR_RUN_SHA, "implementation_sha256": prior.digest(Path(__file__)),
              "fit_development_lock_sha256": pin, "seeds": list(SEEDS), "ages": list(prior.AGES),
              "parameters_per_arm": prior.HIDDEN * (prior.WIDTH + 1), "stored_checkpoints": len(SEEDS) * len(prior.LANES) * len(ARMS) * len(prior.AGES),
              "groups_per_seed_and_role": {role: len(prior.composition_cells(role)) * groups_per_cell
                                           for role, (_, groups_per_cell, _) in prior.ROLE.items()},
              "role_compositions": locked["role_compositions"], "training_order_sha256_by_seed": locked["training_order_sha256_by_seed"],
              "analytic_product_and_split_dot_checks_passed": True, "candidate_reversal_checks_passed": True,
              "strict_threshold": prior.POSITIVE, "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                                                               "threads_per_worker": 1, "dtype": "float64"},
              "bootstrap": {"seed": DRAW_SEED, "paired_seed_draws": DRAWS, "simultaneous_half_width": half_width,
                            "simultaneous_family": "two primary colocated held contrasts",
                            "method": "95th percentile of the maximum absolute centered paired bootstrap deviation"},
              "minimum_area_gain": TARGET, "minimum_positive_seed_count": MIN_SEEDS,
              "joint_amplitude_hypothesis_passed": passes, "contrasts": contrasts, "summary": summary,
              "by_seed": records}
    write(output, result)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "held"))
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    init_worker()
    if args.phase == "fit":
        if args.lock_sha256 is not None or args.output is not None:
            parser.error("Fit phase only produces the training and development lock")
        print(fit_stage(args.checkpoints, args.workers))
    else:
        if args.lock_sha256 is None or args.output is None:
            parser.error("Held phase requires the fit/development digest and a fresh output")
        held_stage(args.checkpoints, args.lock_sha256, args.output, args.workers)


if __name__ == "__main__":
    main()
