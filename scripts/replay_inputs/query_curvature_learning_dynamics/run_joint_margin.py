"""Train and score the frozen generated joint-versus-pointwise margin experiment."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import run as prior
import run_gain as paired


STUDY = "kam-query-curvature-joint-margin-v1"
PROTOCOL_COMMIT = "46249601"
PROTOCOL_SHA = "2330b8ac4b5e3b7d9d91e74c8b296d26a89120e3caf3e6acdbab9f7df22a2140"
GAIN_SOURCE_SHA = "8f878bbf928a638fe6e587f0f67929423ad2d88b84a38b80e13e544b9f96f96a"
LOCK = "joint-margin-development-locked.json"
SEEDS = (913001, 913013, 913027, 913039, 913051, 913067, 913081, 913087, 913103, 913117, 913133, 913147)
OBJECTIVES = ("pointwise", "joint")
HELD_ROLES = paired.HELD_ROLES
PRIMARY_MODES = ("silu", "quadratic")
DRAWS, DRAW_SEED = 20_000, 913181
MIN_AREA_GAIN, MIN_POSITIVE_SEEDS, MIN_ORDINARY_LOWER = .02, 9, -.02
METRICS = ("strict_quartet_accuracy", "nll", "mean_gold_margin", "mean_worst_gold_margin",
           "minimum_gold_margin", "within_family_margin_mse")


def authority():
    return {"study": STUDY, "protocol_sha256": PROTOCOL_SHA, "generator_sha256": paired.PRIOR_RUN_SHA,
            "paired_utility_sha256": GAIN_SOURCE_SHA, "implementation_sha256": prior.digest(Path(__file__))}


def verify_protocol():
    paired.require(prior.digest(Path(__file__).with_name("JOINT_MARGIN_PROTOCOL.md")) == PROTOCOL_SHA
                   and prior.digest(Path(prior.__file__)) == paired.PRIOR_RUN_SHA
                   and prior.digest(Path(paired.__file__)) == GAIN_SOURCE_SHA and len(set(SEEDS)) == 12
                   and not set(SEEDS).intersection(set(prior.SEEDS) | set(paired.SEEDS)),
                   "the exact precommitted protocol, frozen generator and fresh seed roster are required")


def objective(gold, name):
    if gold.ndim != 2 or gold.size(-1) != 4 or not gold.shape[0]:
        raise ValueError("the learning objective requires a nonempty batch of complete four-view families")
    if name == "pointwise":
        return F.softplus(-gold).mean()
    if name == "joint":
        return F.softplus(torch.logsumexp(-gold, dim=-1) - gold.new_tensor(4.).log()).mean()
    raise ValueError("unregistered training objective")


@torch.no_grad()
def measure(model, data, mode, lane):
    represented = prior.measure(model, data, mode, lane)
    signed = model(data.query, data.key, mode) * data.target_sign
    within = signed - signed.mean(dim=-1, keepdim=True)
    result = {name: represented[name] for name in ("strict_quartet_accuracy", "nll", "mean_gold_margin")}
    result.update(mean_worst_gold_margin=float(signed.min(dim=-1).values.mean()),
                  minimum_gold_margin=float(signed.min()), within_family_margin_mse=float(within.square().mean()))
    return result


def training_order(seed, groups):
    order, digest = prior.fit_order(seed, groups)
    paired.require(tuple(order.shape) == (prior.AGES[-1], prior.BATCH_GROUPS)
                   and torch.equal(order.reshape(-1, groups).sort(dim=-1).values,
                                   torch.arange(groups).expand(order.numel() // groups, -1)),
                   "complete source exposure or the frozen batch schedule changed")
    return order, digest


def equal_start(initial, data, mode, first_batch):
    model = prior.QueryHead(initial)
    gold = model(data.query[first_batch], data.key[first_batch], mode) * data.target_sign[first_batch]
    paired.require(not bool(torch.count_nonzero(gold)), "paired objectives must start at a common zero function")
    losses = [objective(gold, name) for name in OBJECTIVES]
    parameters = tuple(model.parameters())
    first = torch.autograd.grad(losses[0], (gold, *parameters), retain_graph=True)
    second = torch.autograd.grad(losses[1], (gold, *parameters))
    paired.require(torch.equal(*losses) and all(torch.equal(a, b) for a, b in zip(first, second, strict=True)),
                   "pointwise and joint losses or output/parameter gradients differ at initialization")


def checkpoint_path(root, seed, lane, mode, loss, age):
    return root / str(seed) / lane / mode / loss / f"age-{age}.pt"


def fit_arm(root, seed, lane, mode, loss, initial, fitting, dev, order):
    model = prior.QueryHead(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    checkpoint_path(root, seed, lane, mode, loss, 0).parent.mkdir(parents=True)
    result = {}
    for age in range(prior.AGES[-1] + 1):
        if age:
            batch = order[age - 1]
            optimizer.zero_grad(set_to_none=True)
            gold = model(fitting.query[batch], fitting.key[batch], mode) * fitting.target_sign[batch]
            objective(gold, loss).backward()
            optimizer.step()
        if age in prior.AGES:
            path = checkpoint_path(root, seed, lane, mode, loss, age)
            torch.save({"age": age, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
            result[str(age)] = {"weights_sha256": prior.digest(path), "fit": measure(model, fitting, mode, lane),
                                "development": measure(model, dev, mode, lane)}
    return result


def fit_seed(task):
    root, seed = task
    basis, initial = prior.basis_and_start(seed)
    lanes, common_order = {}, None
    for lane in prior.LANES:
        fitting, dev = (prior.panel(seed, basis, role, lane) for role in ("fit", "development"))
        order, pin = training_order(seed, len(fitting.query))
        paired.require(common_order in (None, pin), "the objective arms must share the exact example order across placements")
        common_order = pin
        by_mode = lanes[lane] = {}
        for mode in prior.ARMS:
            equal_start(initial, fitting, mode, order[0])
            by_mode[mode] = {loss: fit_arm(root, seed, lane, mode, loss, initial, fitting, dev, order) for loss in OBJECTIVES}
            paired.require(by_mode[mode]["pointwise"]["0"] == by_mode[mode]["joint"]["0"],
                           "the objective arms did not serialize the same zero-age model and diagnostics")
    return seed, common_order, lanes


def fit_stage(root, workers):
    verify_protocol()
    roles = prior.role_audit()
    root.mkdir(mode=0o700)
    results = paired.grouped_tasks(fit_seed, ((root, seed) for seed in SEEDS), workers)
    data = authority() | {"stage": "fit_and_development_only", "seeds": list(SEEDS), "ages": list(prior.AGES),
                          "role_compositions": roles, "exact_equal_start_checks": len(SEEDS) * len(prior.LANES) * len(prior.ARMS),
                          "training_order_sha256_by_seed": {str(seed): pin for seed, pin, _ in results},
                          "by_seed": {str(seed): content for seed, _, content in results}}
    paired.write(root / LOCK, data)
    return prior.digest(root / LOCK)


def open_lock(root, pin):
    verify_protocol()
    raw = (root / LOCK).read_bytes()
    paired.require(sha256(raw).hexdigest() == pin, "held scoring requires the sealed fit/development digest")
    record = json.loads(raw)
    paired.require(all(record[name] == value for name, value in authority().items())
                   and record["stage"] == "fit_and_development_only" and tuple(record["seeds"]) == SEEDS
                   and tuple(record["ages"]) == prior.AGES and record["role_compositions"] == prior.role_audit()
                   and record["exact_equal_start_checks"] == len(SEEDS) * len(prior.LANES) * len(prior.ARMS)
                   and set(record["by_seed"]) == set(record["training_order_sha256_by_seed"]) == set(map(str, SEEDS)),
                   "fit/development lock structure or original protocol changed")
    fit_size = len(prior.composition_cells("fit")) * prior.ROLE["fit"][1]
    for seed in SEEDS:
        lanes = record["by_seed"][str(seed)]
        paired.require(set(lanes) == set(prior.LANES)
                       and record["training_order_sha256_by_seed"][str(seed)] == training_order(seed, fit_size)[1],
                       "sealed fit exposure or placement differs")
        for lane, modes in lanes.items():
            paired.require(set(modes) == set(prior.ARMS), "sealed architecture roster differs")
            for mode, objectives in modes.items():
                paired.require(set(objectives) == set(OBJECTIVES), "sealed objective roster differs")
                for loss, trace in objectives.items():
                    paired.require(set(trace) == set(map(str, prior.AGES)), "sealed age roster differs")
                    for age, row in trace.items():
                        path = checkpoint_path(root, seed, lane, mode, loss, int(age))
                        paired.require(set(row) == {"weights_sha256", "fit", "development"}
                                       and all(set(row[name]) == set(METRICS) and all(map(math.isfinite, row[name].values()))
                                               for name in ("fit", "development"))
                                       and prior.digest(path) == row["weights_sha256"],
                                       "checkpoint or sealed fit/development measurements differ")
    return record


def held_seed(task):
    root, seed, lanes = task
    basis, initial = prior.basis_and_start(seed)
    model = prior.QueryHead(initial)
    with torch.no_grad():
        for lane, modes in lanes.items():
            panels = {role: prior.panel(seed, basis, role, lane) for role in HELD_ROLES}
            for mode, objectives in modes.items():
                for loss, trace in objectives.items():
                    for age in prior.AGES:
                        row = trace[str(age)]
                        path = checkpoint_path(root, seed, lane, mode, loss, age)
                        checkpoint = path.read_bytes()
                        paired.require(sha256(checkpoint).hexdigest() == row["weights_sha256"], "checkpoint changed after opening the lock")
                        saved = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
                        paired.require(saved["age"] == age, "checkpoint payload age differs")
                        model.load_state_dict(saved["model"], strict=True)
                        row.update({role: measure(model, panel, mode, lane) for role, panel in panels.items()})
    return seed, lanes


def fitted_metrics(records, lane, mode, loss, role):
    fits = [records[str(seed)][lane][mode][loss] for seed in SEEDS]
    trajectories = collect_path(fits, role)
    return {"strict_log_update_auc": np.array([prior.area(trace, role) for trace in fits]),
            **{name: trajectories[name][:, -1] for name in METRICS}}, trajectories


def collect_path(fits, role):
    return {metric: np.array([[fit[str(age)][role][metric] for age in prior.AGES] for fit in fits])
            for metric in METRICS}


def gate(primary, ordinary_lower, simultaneous_half_width):
    lower = primary["mean"] - simultaneous_half_width
    return {"area_gain_at_least_0p02": primary["mean"] >= MIN_AREA_GAIN,
            "simultaneous_lower_positive": lower > 0,
            "positive_in_at_least_nine_seeds": primary["positive_seed_count"] >= MIN_POSITIVE_SEEDS,
            "ordinary_final_lower_above_minus_0p02": ordinary_lower > MIN_ORDINARY_LOWER}


def summarize(records):
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    draws = rng.integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    summary, comparisons, primary_centered = {}, {}, []
    for lane in prior.LANES:
        summary[lane], comparisons[lane] = {}, {}
        for mode in prior.ARMS:
            summary[lane][mode], comparisons[lane][mode] = {}, {}
            differences = {}
            for role in HELD_ROLES:
                role_summary = summary[lane][mode][role] = {}
                fits = {}
                for loss in OBJECTIVES:
                    fits[loss], trajectories = fitted_metrics(records, lane, mode, loss, role)
                    role_summary[loss] = {"curve_means_by_age": {name: curve.mean(axis=0).tolist()
                                                               for name, curve in trajectories.items()},
                                          "terminal_and_auc_means": {name: float(values.mean()) for name, values in fits[loss].items()}}
                differences[role] = {name: fits["joint"][name] - fits["pointwise"][name] for name in fits["joint"]}
                effect = comparisons[lane][mode][role] = {}
                for name, delta in differences[role].items():
                    effect[name], centered = paired.pointwise(delta, draws)
                    if lane == "colocated" and mode in PRIMARY_MODES and role == "held_double_nuisance" and name == "strict_log_update_auc":
                        primary_centered.append(centered)
            comparisons[lane][mode]["doubled_minus_ordinary_nuisance_effect"] = {
                name: paired.pointwise(differences["held_double_nuisance"][name] - differences["held"][name], draws)[0]
                for name in differences["held"]}

    paired.require(len(primary_centered) == len(PRIMARY_MODES), "the two frozen primary contrasts were not both computed")
    half_width = float(np.quantile(np.abs(primary_centered).max(axis=0), .95))
    primary = {}
    for mode in PRIMARY_MODES:
        record = comparisons["colocated"][mode]
        target = record["held_double_nuisance"]["strict_log_update_auc"]
        ordinary = record["held"]["strict_quartet_accuracy"]
        mean = target["mean"]
        checks = gate(target, ordinary["paired_pointwise_95_interval"][0], half_width)
        primary[mode] = {**target, "paired_simultaneous_95_interval": [mean - half_width, mean + half_width],
                         "ordinary_terminal_held_accuracy_effect": ordinary, "checks": checks,
                         "advances": all(checks.values())}
    return summary, comparisons, primary, half_width


def held_stage(root, pin, output, workers):
    paired.require(not output.exists() and not output.is_symlink(), "held result already exists")
    frozen = open_lock(root, pin)
    tasks = ((root, seed, frozen["by_seed"][str(seed)]) for seed in SEEDS)
    records = {str(seed): content for seed, content in paired.grouped_tasks(held_seed, tasks, workers)}
    summary, comparisons, primary, half_width = summarize(records)
    paired.require(prior.digest(root / LOCK) == pin, "held scoring changed the committed fit/development lock")
    result = authority() | {"protocol_commit": PROTOCOL_COMMIT, "fit_development_lock_sha256": pin,
                            "seeds": list(SEEDS), "ages": list(prior.AGES), "role_compositions": frozen["role_compositions"],
                            "groups_per_stage": {role: len(prior.composition_cells(role)) * setting[1]
                                                 for role, setting in prior.ROLE.items()},
                            "training_order_sha256_by_seed": frozen["training_order_sha256_by_seed"],
                            "exact_equal_start_checks": frozen["exact_equal_start_checks"], "parameters_per_head": prior.HIDDEN * (prior.WIDTH + 1),
                            "stored_checkpoints": len(SEEDS) * len(prior.LANES) * len(prior.ARMS) * len(OBJECTIVES) * len(prior.AGES),
                            "strict_margin_threshold": prior.POSITIVE,
                            "paired_effect_direction": "joint minus pointwise unless identified as its doubled-minus-ordinary nuisance interaction",
                            "scope": "generated rotated two-factor families only",
                            "bootstrap": {"draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64", "unit": "paired fitted seed",
                                          "simultaneous_half_width": half_width, "family": "two primary effects",
                                          "simultaneous_method": "95th percentile of maximum absolute centered deviation",
                                          "secondary_method": "pointwise percentile endpoints on the same paired draws"},
                            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "threads_per_worker": 1,
                                        "dtype": "float64"},
                            "summary": summary, "comparisons": comparisons, "primary": primary, "by_seed": records}
    paired.write(output, result)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "held"))
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    paired.init_worker()
    if args.phase == "fit":
        if args.lock_sha256 is not None or args.output is not None:
            parser.error("fit writes only the private checkpoint archive and fit/development lock")
        print(fit_stage(args.checkpoints, args.workers))
    else:
        if args.lock_sha256 is None or args.output is None:
            parser.error("held requires the fit/development digest and a fresh aggregate destination")
        held_stage(args.checkpoints, args.lock_sha256, args.output, args.workers)


if __name__ == "__main__":
    main()
