"""Score amplitude arms on actual checkpoint blends at independently matched fit NLL."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import run_gain as gain


STUDY = "kam-query-curvature-amplitude-matched-fit-loss-v1"
LOCK = "matched-fit-loss.lock.json"
RESULT = "matched-fit-loss.safe.json"
PRIOR_LOCK_SHA256 = "7238d82d2f54e40ec68615b36a84bb656e43dcf3d2e65d0252b96682588a7733"
GAIN_RUN_SHA256 = "8f878bbf928a638fe6e587f0f67929423ad2d88b84a38b80e13e544b9f96f96a"
TARGETS = ("0.50", "0.25", "0.125", "0.0625")
FIT_TOLERANCE, SOLVE_TOLERANCE = 2e-9, 1e-11
DRAWS, DRAW_SEED = 20_000, 918197
METRICS = ("strict_quartet_accuracy", "nll")


def first_bracket(trace, target, ages=gain.prior.AGES):
    lowest = float(trace[str(ages[0])]["fit"]["nll"])
    if not math.isfinite(lowest) or lowest < target:
        raise ValueError("first recorded fit NLL is already below the target")
    if lowest == target:
        return ages[0], ages[0]
    for early, late in zip(ages[:-1], ages[1:], strict=True):
        low_age_loss = float(trace[str(early)]["fit"]["nll"])
        high_age_loss = float(trace[str(late)]["fit"]["nll"])
        if not math.isfinite(low_age_loss) or not math.isfinite(high_age_loss):
            raise ValueError("the fit NLL tape contains a nonfinite checkpoint")
        if low_age_loss > target >= high_age_loss:
            return early, late
    return None


def load_parameters(root, seed, lane, arm, age, entry):
    path = root / str(seed) / lane / arm / f"age-{age}.pt"
    content = path.read_bytes()
    if sha256(content).hexdigest() != entry["weights_sha256"]:
        raise ValueError("an endpoint changed after its original fit lock was checked")
    saved = torch.load(BytesIO(content), weights_only=True, map_location="cpu")
    state = saved["model"]
    if (saved["age"] != age or set(state) != {"inward", "outward"}
            or any(value.dtype != torch.float64 or not bool(torch.isfinite(value).all()) for value in state.values())):
        raise ValueError("model parameters differ from the original finite float64 readout")
    return state


def mix_states(left, right, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("parameter interpolation weight is out of range")
    if alpha == 0.:
        return left
    if alpha == 1.:
        return right
    return {name: torch.lerp(left[name], right[name], alpha) for name in left}


def parameter_pin(state):
    digest = sha256()
    for name in sorted(state):
        array = state[name].detach().cpu().numpy().astype("<f8", copy=False)
        digest.update(json.dumps((name, array.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@torch.no_grad()
def loss_at(model, state, data, arm):
    model.load_state_dict(state, strict=True)
    signed = model(data.query, data.key, arm) * data.target_sign
    value = float(F.softplus(-signed).mean())
    if not math.isfinite(value):
        raise ValueError("parameter interpolation produced a nonfinite fitting loss")
    return value


def solve_alpha(loss, target):
    lo, hi = 0., 1.
    upper_loss, lower_loss = loss(lo), loss(hi)
    if not upper_loss + SOLVE_TOLERANCE >= target >= lower_loss - SOLVE_TOLERANCE:
        raise ValueError("real endpoint NLLs no longer bracket the locked target")
    if abs(upper_loss - target) <= SOLVE_TOLERANCE:
        return lo, upper_loss
    if abs(lower_loss - target) <= SOLVE_TOLERANCE:
        return hi, lower_loss
    for _ in range(65):
        alpha = (lo + hi) / 2
        value = loss(alpha)
        if abs(value - target) <= SOLVE_TOLERANCE:
            return alpha, value
        if value > target:
            lo = alpha
        else:
            hi = alpha
    raise ValueError("fixed parameter bisection failed to reach the required fitting-loss tolerance")


def fixture():
    # One fixed query direction and a varying output weight give a closed-form
    # inverse for the achieved softplus loss on actual generated inputs.
    initial = torch.zeros((gain.prior.HIDDEN, gain.prior.WIDTH), dtype=torch.float64)
    initial[0, 0] = 1.
    head = gain.GainHead(initial)
    early = {name: value.detach().clone() for name, value in head.state_dict().items()}
    late = {name: value.clone() for name, value in early.items()}
    late["outward"][0] = 4.
    inputs = torch.zeros((3, 4, gain.prior.WIDTH), dtype=torch.float64)
    inputs[..., 0] = 1.
    keys = torch.ones((3, 4), dtype=torch.float64)
    sample = gain.prior.Panel(inputs, keys, keys.clone())
    target = .25
    arm = "silu_double"
    slope = 4 * (1 + 2 * math.tanh(.5))
    analytic_alpha = -math.log(math.expm1(target)) / slope

    def evaluate(alpha):
        return loss_at(head, mix_states(early, late, alpha), sample, arm)

    alpha, matched = solve_alpha(evaluate, target)
    interpolated_metric_alpha = (evaluate(0) - target) / (evaluate(0) - evaluate(1))
    trace = {str(age): {"fit": {"nll": value}} for age, value in ((0, .69), (1, .21), (2, .35), (4, .11))}
    if (abs(alpha - analytic_alpha) > 1e-10 or abs(matched - target) > FIT_TOLERANCE
            or abs(evaluate(interpolated_metric_alpha) - target) < .03
            or first_bracket(trace, target, ages=(0, 1, 2, 4)) != (0, 1)
            or first_bracket(trace, .06, ages=(0, 1, 2, 4)) is not None):
        raise AssertionError("generated parameter-match or first-crossing control failed")
    return {"target_nll": target, "analytic_parameter_alpha": analytic_alpha,
            "solved_parameter_alpha": alpha, "realized_nll": matched,
            "fit_nll_from_naive_metric_interpolation_alpha": evaluate(interpolated_metric_alpha),
            "first_recorded_crossing_and_censoring_passed": True}


def match(root, original):
    records = {}
    for seed in gain.SEEDS:
        basis, initial = gain.prior.basis_and_start(seed)
        per_seed = records[str(seed)] = {}
        for lane in gain.prior.LANES:
            fitting = gain.prior.panel(seed, basis, "fit", lane)
            per_lane = per_seed[lane] = {}
            for arm in gain.ARMS:
                model = gain.GainHead(initial)
                trace = original["by_seed"][str(seed)][lane][arm]
                per_arm = per_lane[arm] = {}
                cached = {}
                for name in TARGETS:
                    target = float(name)
                    bracket = first_bracket(trace, target)
                    if bracket is None:
                        per_arm[name] = None
                        continue
                    ages = list(bracket)
                    for age in ages:
                        if age not in cached:
                            entry = trace[str(age)]
                            state = load_parameters(root, seed, lane, arm, age, entry)
                            measured = loss_at(model, state, fitting, arm)
                            if abs(measured - entry["fit"]["nll"]) > SOLVE_TOLERANCE:
                                raise ValueError("recomputed endpoint fitting loss differs from the original lock")
                            cached[age] = state
                    early, late = (cached[age] for age in ages)

                    def evaluate(alpha):
                        return loss_at(model, mix_states(early, late, alpha), fitting, arm)

                    alpha, realized = solve_alpha(evaluate, target)
                    if abs(realized - target) > FIT_TOLERANCE:
                        raise AssertionError("real model missed the fitting-loss target")
                    per_arm[name] = {"bracket_ages": ages, "endpoint_fit_nll": [trace[str(age)]["fit"]["nll"] for age in ages],
                                     "endpoint_sha256": [trace[str(age)]["weights_sha256"] for age in ages],
                                     "parameter_alpha": alpha, "realized_fit_nll": realized,
                                     "parameter_sha256": parameter_pin(mix_states(early, late, alpha))}
    return records


def paired_schedule(matched):
    schedule = {}
    for target in TARGETS:
        by_target = schedule[target] = {}
        for lane in gain.prior.LANES:
            by_lane = by_target[lane] = {}
            for contrast, (large, ordinary) in gain.CONTRASTS.items():
                planned = by_lane[contrast] = []
                for seed in gain.SEEDS:
                    arms = matched[str(seed)][lane]
                    bigger, control = arms[large][target], arms[ordinary][target]
                    if bigger is not None and control is not None:
                        planned.append({"seed": seed, "equal_update_age": control["bracket_ages"][1]})
    return schedule


def run_fit_phase(root, original, path, control):
    matched = match(root, original)
    value = {"study": STUDY, "stage": "fit-only lock before held panels", "original_fit_lock_sha256": PRIOR_LOCK_SHA256,
             "diagnostic_sha256": gain.prior.digest(Path(__file__)), "fit_nll_targets": TARGETS,
             "maximum_fit_nll_error": FIT_TOLERANCE, "generated_control": control,
             "matched_states": matched, "paired_schedule": paired_schedule(matched)}
    gain.write(path, value)
    return gain.prior.digest(path)


def state_at_match(root, seed, lane, arm, entry, trace):
    ages = entry["bracket_ages"]
    if entry["endpoint_sha256"] != [trace[str(age)]["weights_sha256"] for age in ages]:
        raise ValueError("sealed diagnostic state refers to different checkpoint bytes")
    early, late = (load_parameters(root, seed, lane, arm, age, trace[str(age)]) for age in ages)
    state = mix_states(early, late, entry["parameter_alpha"])
    if parameter_pin(state) != entry["parameter_sha256"]:
        raise ValueError("parameter interpolation failed to reproduce the sealed state")
    return state


def score(root, original, lock_path, lock_pin):
    if gain.prior.digest(lock_path) != lock_pin:
        raise ValueError("the fit-only lock changed before held scoring")
    lock = json.loads(lock_path.read_bytes())
    if lock["study"] != STUDY or lock["stage"] != "fit-only lock before held panels":
        raise ValueError("held scoring requires the sealed diagnostic role and schedule")
    plan, matches = lock["paired_schedule"], lock["matched_states"]
    if paired_schedule(matches) != plan:
        raise ValueError("paired membership or equal-update reference changed")
    # Creating these panels is intentionally below the persisted fit-only barrier.
    bases = {seed: gain.prior.basis_and_start(seed) for seed in gain.SEEDS}
    panels = {(seed, lane): {role: gain.prior.panel(seed, bases[seed][0], role, lane) for role in gain.HELD_ROLES}
              for seed in gain.SEEDS for lane in gain.prior.LANES}
    results = {}
    for target, lanes in plan.items():
        by_target = results[target] = {}
        for lane, contrasts in lanes.items():
            by_lane = by_target[lane] = {}
            for name, schedule in contrasts.items():
                by_contrast = by_lane[name] = []
                for selected in schedule:
                    seed, equal_age = selected["seed"], selected["equal_update_age"]
                    model = gain.GainHead(bases[seed][1])
                    record = {"seed": seed, "equal_update_age": equal_age, "arms": {}}
                    for arm in gain.CONTRASTS[name]:
                        trace = original["by_seed"][str(seed)][lane][arm]
                        matched = matches[str(seed)][lane][arm][target]
                        if first_bracket(trace, float(target)) != tuple(matched["bracket_ages"]):
                            raise ValueError("the diagnostic lock moved off the first recorded fit crossing")
                        if abs(matched["realized_fit_nll"] - float(target)) > FIT_TOLERANCE:
                            raise ValueError("fit NLL in the diagnostic lock misses the target")
                        matched_state = state_at_match(root, seed, lane, arm, matched, trace)
                        equal_state = load_parameters(root, seed, lane, arm, equal_age, trace[str(equal_age)])
                        outcomes = record["arms"][arm] = {}
                        for scope, state in (("matched_fit_nll", matched_state), ("equal_update", equal_state)):
                            model.load_state_dict(state, strict=True)
                            outcomes[scope] = {}
                            for role, panel in panels[(seed, lane)].items():
                                measured = gain.prior.measure(model, panel, arm, lane)
                                outcomes[scope][role] = {metric: measured[metric] for metric in METRICS}
                    by_contrast.append(record)
    if gain.prior.digest(lock_path) != lock_pin:
        raise ValueError("held scoring changed the fit-only seal")
    return results


def summarize(results, matches):
    return {target: {lane: {name: summary_cell(rows, matches, target, lane, name)
                            for name, rows in contrasts.items()}
                     for lane, contrasts in lanes.items()}
            for target, lanes in results.items()}


def summary_cell(rows, matches, target, lane, name):
    arms = gain.CONTRASTS[name]
    seeds = [row["seed"] for row in rows]
    result = {"eligible_seeds": seeds, "paired_seeds": len(seeds),
              "missing_seeds": sorted(set(gain.SEEDS) - set(seeds))}
    if not rows:
        return result
    result["right_bracket_ages_by_arm"] = {arm: [matches[str(seed)][lane][arm][target]["bracket_ages"][1]
                                                 for seed in seeds] for arm in arms}
    draws = np.random.default_rng(DRAW_SEED).integers(len(seeds), size=(DRAWS, len(seeds)))
    for scope in ("matched_fit_nll", "equal_update"):
        document = result[scope] = {}
        for role in gain.HELD_ROLES:
            document[role] = {}
            for metric in METRICS:
                left, right = [np.array([row["arms"][arm][scope][role][metric] for row in rows]) for arm in arms]
                paired = gain.pointwise(left - right, draws)[0]
                document[role][metric] = {"mean_by_arm": {arms[0]: float(left.mean()), arms[1]: float(right.mean())},
                                          "treated_minus_control": paired}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if gain.prior.digest(Path(gain.__file__)) != GAIN_RUN_SHA256:
        raise ValueError("the original 96-fit runner changed")
    if args.output_dir.exists():
        raise ValueError("the diagnostic requires a fresh output directory")
    args.output_dir.mkdir(mode=0o700)
    original = gain.open_lock(args.checkpoints, PRIOR_LOCK_SHA256)
    control = fixture()
    lock_path = args.output_dir / LOCK
    pin = run_fit_phase(args.checkpoints, original, lock_path, control)
    # Reopen the persisted lock for the held scoring phase and for report statistics.
    records = score(args.checkpoints, original, lock_path, pin)
    match_receipt = json.loads(lock_path.read_bytes())
    summary = summarize(records, match_receipt["matched_states"])
    realized = [abs(entry["realized_fit_nll"] - float(target)) for lanes in match_receipt["matched_states"].values()
                for arms in lanes.values() for targets in arms.values() for target, entry in targets.items() if entry is not None]
    gain.write(args.output_dir / RESULT, {"study": STUDY, "original_fit_lock_sha256": PRIOR_LOCK_SHA256,
               "matching_lock_sha256": pin, "fit_nll_targets": TARGETS, "matched_states": len(realized),
               "largest_realized_fit_nll_error": max(realized), "bootstrap_draws": DRAWS, "bootstrap_seed": DRAW_SEED,
               "held_selection_used": False, "generated_control": control, "summary": summary, "by_pair": records})


if __name__ == "__main__":
    main()
