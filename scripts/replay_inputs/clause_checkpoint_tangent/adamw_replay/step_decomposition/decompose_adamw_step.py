"""Native arithmetic and frozen local teacher work for the generated clause replay."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from hashlib import sha256
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.optim import adam, adamw, optimizer as optim_base


PROSPECT_SHA = "17bf2a52c2c4206e522dca4ae1fcf92d2a38faf2de9dcafa454dadd2734bb6e4"
PREVIOUS_PROSPECT_SHA = "99700f0c75f7b125f11db0b755786608c84fdfb906689e91501ff4d4686723b3"
PREVIOUS_REPLAY_SHA = "08ad3b95272abeb6f298742d3b60de497ef01c4c182298aba8d5dd18a13fb9f3"
PREVIOUS_AGGREGATE_SHA = "ac04006e43ead4dd265e3b64604bf56d2afeb61813c5607745b69c4f421b1b72"
FIT_LOCK_SHA = "517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde"
TORCH_SOURCES = {"adamw.py": "54299056b7745c162192132bb6028f3387c05ff4203518ff0240058584968312",
                 "adam.py": "691246e104a54c3ff985922a4f551aea088c06c3358a18861e59c34a920d21e1",
                 "optimizer.py": "42df31dfcefe83890047b0922c85b04210e9c3f9b039b6ea311f875bd7444c2e"}
STUDY = "kam-generated-clause-adamw-teacher-step-decomposition-v1"
START_STEP, STOP_STEP = 5, 16
ETA, WEIGHT_DECAY = .045, .001
BETAS, EPS = (.9, .999), 1e-8
F64_GUARD = 128 * torch.finfo(torch.float64).eps
SCALE_LO, SCALE_HI = .75, 1.25
OPT_FIELDS = ("step", "exp_avg", "exp_avg_sq")
BASELINES = ("raw", "diagonal")
SIGN_CLASSES = ("positive", "negative", "numerically_unresolved")
RANGE_CLASSES = ("strictly_positive", "strictly_negative", "both_strict_signs", "boundary_or_numerically_unresolved")
TEACHER_TERMS = ("raw_current", "diagonal_current", "first_moment_substitution", "weight_decay",
                 "arithmetic_remainder", "decay_rounding", "addcdiv_rounding", "realized_first_order",
                 "realized_effective", "finite_excess")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def signed(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f"Protected authority differs: {path.name}")
    return data


def json_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def original_module(path):
    code = signed(path, PREVIOUS_REPLAY_SHA)
    spec = importlib.util.spec_from_file_location("sealed_original_clauses_adamw", path)
    require(spec is not None and spec.loader is not None, "cannot resolve original AdamW replay")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(code, str(path), "exec"), module.__dict__)
    require(module.PROSPECT == PREVIOUS_PROSPECT_SHA and module.FIT_LOCK == FIT_LOCK_SHA
            and module.RATE == ETA and module.DECAY == WEIGHT_DECAY and module.BATCH == 32
            and module.SEEDS == tuple(range(731531, 731543))
            and module.ARMS == ("full", "frozen_factors", "direct_matrix"),
            "original methodology differs from frozen follow-up")
    return module


def verify_runtime():
    require(str(torch.__version__) == "2.10.0" and torch.get_default_dtype() == torch.float32
            and torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled(),
            "unexpected runtime, dtype or CPU determinism")
    for module in (adamw, adam, optim_base):
        path = Path(inspect.getsourcefile(module))
        signed(path, TORCH_SOURCES[path.name])
    require(optim_base._get_scalar_dtype() == torch.float32, "CPU scalar step dtype changed")


def verify_optimizer(model, optimizer):
    require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1,
            "unexpected optimizer class or parameter groups")
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    group = optimizer.param_groups[0]
    require(tuple(map(id, group["params"])) == tuple(map(id, params.values())), "active parameter order differs")
    config = {k: v for k, v in group.items() if k != "params"}
    require(config == {"lr": ETA, "betas": BETAS, "eps": EPS, "weight_decay": WEIGHT_DECAY,
                       "amsgrad": False, "maximize": False, "foreach": None, "capturable": False,
                       "differentiable": False, "fused": None, "decoupled_weight_decay": True},
            "optimizer group differs from registered AdamW")
    require(optim_base._default_to_fused_or_foreach(group["params"], False, use_fused=False) == (False, False),
            "native runtime does not dispatch to non-fused single-tensor AdamW")
    return params


def word(tensor):
    return tensor.detach().contiguous().view(torch.int32)


def same_words(left, right):
    return (left.dtype == right.dtype == torch.float32 and left.shape == right.shape
            and left.stride() == right.stride() and left.storage_offset() == right.storage_offset()
            and torch.equal(word(left), word(right)))


def clone_fp32(value):
    require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
            and value.layout == torch.strided and value.dtype == torch.float32 and value.storage_offset() == 0
            and bool(torch.isfinite(value).all()), "observed nonfinite or non-native FP32 word layout")
    clone = value.detach().clone(memory_format=torch.preserve_format)
    require(same_words(value, clone), "snapshot does not reproduce optimizer input layout")
    return clone


def snapshot_slot(optimizer, parameter, step, *, allow_empty=False):
    state = optimizer.state.get(parameter)
    if state is None:
        require(allow_empty and step == 0, "previous optimizer state is missing")
        zero = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        return {"step": torch.zeros((), dtype=torch.float32), "exp_avg": zero, "exp_avg_sq": zero.clone()}
    require(set(state) == set(OPT_FIELDS), "native AdamW state field mismatch")
    result = {key: clone_fp32(state[key]) for key in OPT_FIELDS}
    require(result["step"].shape == () and float(result["step"]) == step
            and all(result[key].shape == parameter.shape and result[key].stride() == parameter.stride()
                    for key in ("exp_avg", "exp_avg_sq"))
            and bool((result["exp_avg_sq"] >= 0.).all()), "moment shape, stride, nonnegativity or counter mismatch")
    return result


def native_update(theta, gradient, previous, after, theta_new, t):
    """Independently rebuild moments, denominator, decay and addcdiv on clones."""
    b1, b2 = (1. - beta ** t for beta in BETAS)
    one = previous["exp_avg"].clone().lerp_(gradient, 1. - BETAS[0])
    two = previous["exp_avg_sq"].clone().mul_(BETAS[1]).addcmul_(gradient, gradient, value=1. - BETAS[1])
    require(same_words(one, after["exp_avg"]) and same_words(two, after["exp_avg_sq"]),
            "native first or second moment words did not reconstruct")
    denom = (after["exp_avg_sq"].sqrt() / (b2 ** .5)).add_(EPS)
    require(denom.dtype == torch.float32 and bool(torch.isfinite(denom).all()) and bool((denom > 0.).all()),
            "native denominator is not finite positive FP32")
    decayed = theta.clone().mul_(1. - ETA * WEIGHT_DECAY)
    candidate = decayed.clone().addcdiv_(after["exp_avg"], denom, value=-ETA / b1)
    require(same_words(candidate, theta_new), "native AdamW decay and addcdiv do not reproduce post-step words")
    return denom, decayed


def guard(*scales):
    return F64_GUARD * max(1., *scales)


def max_error(left, right, *, scale, message):
    error = float((left - right).abs().max()) if isinstance(left, torch.Tensor) else abs(left - right)
    require(math.isfinite(error) and error <= guard(scale), message)
    return error


def step_vectors(theta, gradient, previous, after, theta_new, t):
    denom, decayed = native_update(theta, gradient, previous, after, theta_new, t)
    old, new, grad = theta.double(), theta_new.double(), gradient.double()
    b1, b2 = (1. - beta ** t for beta in BETAS)
    scale = ETA / denom.double()
    m_hat = after["exp_avg"].double() / b1
    raw = -ETA * grad
    current = -scale * grad
    substitution = -scale * (m_hat - grad)
    weight = -ETA * WEIGHT_DECAY * old
    observed = new - old
    arithmetic = observed - (current + substitution + weight)
    r_decay = decayed.double() - old - weight
    r_add = new - decayed.double() + scale * m_hat
    diag = (after["exp_avg_sq"].double().sqrt() / (b2 ** .5)) + EPS
    error = max_error(arithmetic, r_decay + r_add, scale=float(observed.abs().sum()),
                      message="independent arithmetic remainder did not close")
    return {"raw_current": raw, "diagonal_current": current, "first_moment_substitution": substitution,
            "weight_decay": weight, "arithmetic_remainder": arithmetic, "decay_rounding": r_decay,
            "addcdiv_rounding": r_add, "realized_first_order": observed}, {
                "arithmetic_coordinate_closure_max_abs": error,
                "native_denom_minus_fp64_formula_max_abs": float((denom.double() - diag).abs().max()),
                "native_denom_min": float(denom.min()),
                "native_denom_max": float(denom.max()),
            }


def pullbacks(old, teacher):
    if "matrix" in old:
        return {"matrix": teacher}
    l, r, w = (old[key] for key in ("left", "right", "out"))
    right_in_left_basis = r @ teacher.T
    return {"left": w[:, None] * right_in_left_basis,
            "right": w[:, None] * (l @ teacher),
            "out": (l * right_in_left_basis).sum(dim=1)}


def signed_class(value, error):
    if value > error:
        return "positive"
    if value < -error:
        return "negative"
    return "numerically_unresolved"


def certificate(values):
    positive = math.fsum(max(value, 0.) for value in values)
    negative = math.fsum(max(-value, 0.) for value in values)
    current = math.fsum(values)
    lo, hi = SCALE_LO * positive - SCALE_HI * negative, SCALE_HI * positive - SCALE_LO * negative
    error = guard(SCALE_HI * (positive + negative))
    if lo > error:
        robust = "strictly_positive"
    elif hi < -error:
        robust = "strictly_negative"
    elif lo < -error and hi > error:
        robust = "both_strict_signs"
    else:
        robust = "boundary_or_numerically_unresolved"
    return {"lower": lo, "upper": hi, "nominal": signed_class(current, error), "robust": robust}


def teacher_terms(legacy, old, new, grad, teacher, native, t, inherited):
    terms, diagnostics = {}, {}
    for key, record in native.items():
        terms[key], diagnostics[key] = step_vectors(*record, t)

    teacher_pb = pullbacks(old, teacher)
    valid = tuple(terms)
    projected, direct_error = {}, 0.
    for name in TEACHER_TERMS[:-2]:
        step = {key: terms[key][name] if key in terms else torch.zeros_like(weight)
                for key, weight in old.items()}
        score = math.fsum(float((teacher_pb[key] * step[key]).sum()) for key in valid)
        by_jvp = float((sum(legacy.linear_terms(old, step).values()) * teacher).sum())
        direct_error = max(direct_error, max_error(score, by_jvp,
                           scale=math.fsum(float((teacher_pb[key] * step[key]).abs().sum()) for key in valid),
                           message="teacher pullback disagrees with independent original JVP"))
        projected[name] = score

    subtotal = math.fsum(projected[k] for k in ("diagonal_current", "first_moment_substitution",
                                               "weight_decay", "arithmetic_remainder"))
    first_order = projected["realized_first_order"]
    closure = max_error(first_order, subtotal, scale=math.fsum(abs(v) for v in projected.values()),
                        message="first-order optimizer terms do not close")
    observed = inherited["actual_teacher_projection"]
    comparison = inherited.get("linearized_step_teacher_projection", observed)
    prior_jvp_error = max_error(first_order, comparison, scale=abs(comparison),
                                message="teacher movement differs from inherited exact optimizer replay")
    raw_error = max_error(projected["raw_current"], inherited["euclidean_scaled_teacher_projection"],
                          scale=abs(projected["raw_current"]), message="raw teacher gradient projection changed")
    projected.update({"realized_effective": observed, "finite_excess": observed - first_order})
    boxes = {}
    for name in BASELINES:
        component = name + "_current"
        coefficients = [value for key in valid
                        for value in (teacher_pb[key] * terms[key][component]).flatten().tolist()]
        boxes[name] = certificate(coefficients)
    train_work = {name: math.fsum(float((grad[key] * terms[key][name + "_current"]).sum()) for key in valid)
                  for name in BASELINES}
    any_nonzero = any(bool(grad[key].any()) for key in valid)
    require((not any_nonzero) or all(value < 0. for value in train_work.values()),
            "current-gradient training descent conflicts with observed positive scale")
    return {"teacher_projection": projected, "train_work": train_work, "box": boxes,
            "checks": {"independent_jvp_max_abs": direct_error, "optimizer_closure_abs": closure,
                       "inherited_first_order_abs": prior_jvp_error, "inherited_raw_abs": raw_error,
                       **{key: (min if key == "native_denom_min" else max)(diag[key] for diag in diagnostics.values())
                          for key in next(iter(diagnostics.values()))},
                       "native_active_buffers_reconstructed": len(valid)}}


def recorder_factory(legacy, teacher, rows, first=START_STEP, last=STOP_STEP):
    base = legacy.Recorder

    class Recorder(base):
        def __init__(self, model, optimizer):
            self.t = 0
            self.active = verify_optimizer(model, optimizer)
            self.native = None
            super().__init__(model, optimizer)

        def before_step(self, optimizer, raw_args, raw_kwargs):
            super().before_step(optimizer, raw_args, raw_kwargs)
            self.t += 1
            if first <= self.t <= last:
                self.native = {key: [clone_fp32(param), clone_fp32(param.grad),
                                     snapshot_slot(optimizer, param, self.t - 1, allow_empty=True)]
                               for key, param in self.active.items()}

        def after_step(self, optimizer, raw_args, raw_kwargs):
            super().after_step(optimizer, raw_args, raw_kwargs)
            if self.native is not None:
                for key, param in self.active.items():
                    self.native[key].extend((snapshot_slot(optimizer, param, self.t), clone_fp32(param)))

        def consume(self):
            old, new, g = super().consume()
            if self.native is not None:
                require(all(torch.equal(record[1].double(), g[key]) for key, record in self.native.items()),
                        "augmented observer current gradient differs from original observer")
                arm = "direct_matrix" if tuple(old) == ("matrix",) else "full" if len(self.active) == 3 else "frozen_factors"
                inherited = legacy.diagnose_step(old, new, g, teacher, arm)
                rows.append(teacher_terms(legacy, old, new, g, teacher, self.native, self.t, inherited))
                self.native = None
            return old, new, g

    return Recorder


def mean(values):
    return math.fsum(values) / len(values)


def summarize_steps(rows):
    require(len(rows) == STOP_STEP - START_STEP + 1, "incomplete matched 128-to-512 update window")
    teacher = {key: mean([row["teacher_projection"][key] for row in rows]) for key in TEACHER_TERMS}
    checks = {key: (min if key == "native_denom_min" else
                    sum if key == "native_active_buffers_reconstructed" else max)(r["checks"][key] for r in rows)
              for key in rows[0]["checks"]}
    signs = {name: {status: sum(row["box"][name]["nominal"] == status for row in rows)
                    for status in SIGN_CLASSES} for name in BASELINES}
    robustness = {name: {status: sum(row["box"][name]["robust"] == status for row in rows)
                         for status in RANGE_CLASSES} for name in BASELINES}
    sign_transitions = dict(Counter(f'{row["box"]["raw"]["nominal"]}->{row["box"]["diagonal"]["nominal"]}'
                                    for row in rows))
    robust_transitions = dict(Counter(f'{row["box"]["raw"]["robust"]}->{row["box"]["diagonal"]["robust"]}'
                                      for row in rows))
    endpoints = {name: {bound: mean([row["box"][name][bound] for row in rows]) for bound in ("lower", "upper")}
                 for name in BASELINES}
    return {"updates": len(rows), "teacher_projection": teacher, "numeric_checks": checks,
            "training_current_gradient_work": {name: mean([row["train_work"][name] for row in rows])
                                               for name in BASELINES},
            "step_sign_counts": signs, "step_robustness_counts": robustness,
            "raw_to_diagonal_sign_counts": sign_transitions, "raw_to_diagonal_robustness_counts": robust_transitions,
            "mean_step_certificate_endpoints": endpoints}


def sum_counts(summaries, key, subkey=None):
    counts = Counter()
    for row in summaries:
        counts.update(row[key] if subkey is None else row[key][subkey])
    return dict(counts)


def summarize_fits(summaries):
    by_term = {key: [row["teacher_projection"][key] for row in summaries] for key in TEACHER_TERMS}
    return {"fixed_fits": len(summaries), "total_updates": sum(row["updates"] for row in summaries),
            "teacher_projection": {key: {"mean": mean(v), "min_fit": min(v), "max_fit": max(v),
                                         "positive_fits": sum(x > 0. for x in v), "negative_fits": sum(x < 0. for x in v)}
                                   for key, v in by_term.items()},
            "numeric_checks": {
                key: (min if key == "native_denom_min" else sum if key == "native_active_buffers_reconstructed" else max)(
                    row["numeric_checks"][key] for row in summaries) for key in summaries[0]["numeric_checks"]},
            "training_current_gradient_work": {name: mean([row["training_current_gradient_work"][name] for row in summaries])
                                               for name in BASELINES},
            "step_sign_counts": {name: sum_counts(summaries, "step_sign_counts", name) for name in BASELINES},
            "step_robustness_counts": {name: sum_counts(summaries, "step_robustness_counts", name) for name in BASELINES},
            "raw_to_diagonal_sign_counts": sum_counts(summaries, "raw_to_diagonal_sign_counts"),
            "raw_to_diagonal_robustness_counts": sum_counts(summaries, "raw_to_diagonal_robustness_counts"),
            "mean_step_certificate_endpoints": {
                name: {bound: mean([row["mean_step_certificate_endpoints"][name][bound] for row in summaries])
                       for bound in ("lower", "upper")} for name in BASELINES}}


def paired_terms(summaries, seeds, control):
    result = {}
    for term in TEACHER_TERMS:
        values = [summaries[str(seed)]["full"]["teacher_projection"][term] -
                  summaries[str(seed)][control]["teacher_projection"][term] for seed in seeds]
        result[term] = {"mean": mean(values), "min_fit": min(values), "max_fit": max(values),
                        "positive_fits": sum(value > 0. for value in values),
                        "negative_fits": sum(value < 0. for value in values)}
    return result


def analyze(args):
    signed(args.prospect, PROSPECT_SHA)
    legacy = original_module(args.previous_runner)
    require(not args.previous_primary.samefile(args.previous_replay), "prior independent aggregates are one file")
    old_bytes = signed(args.previous_primary, PREVIOUS_AGGREGATE_SHA)
    require(old_bytes == signed(args.previous_replay, PREVIOUS_AGGREGATE_SHA), "prior separate replays disagree")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify_runtime()
    fixed = {}
    call_inherited = legacy.run_fit

    def run_fit(parameterization, reference, family, teacher, lock, seed, arm, archive, temp):
        rows = []
        observer = recorder_factory(legacy, teacher, rows)
        with patch.object(legacy, "Recorder", observer):
            unchanged = call_inherited(parameterization, reference, family, teacher, lock, seed, arm, archive, temp)
        summary = summarize_steps(rows)
        require(summary["updates"] == unchanged["windows"]["128_to_512"]["updates"],
                "reanalysis and inherited report window count differ")
        fixed.setdefault(str(seed), {})[arm] = summary
        return unchanged

    with patch.object(legacy, "run_fit", run_fit):
        unchanged = legacy.replay(Namespace(prospect=args.previous_prospect, runner=args.runner, generator=args.generator,
                                           selection=args.selection, archive=args.archive, out=args.out))
    require(json_bytes(unchanged) == old_bytes, "augmented run did not reproduce the entire previous aggregate")
    require(set(fixed) == set(map(str, legacy.SEEDS)) and all(set(row) == set(legacy.ARMS) for row in fixed.values()),
            "roster differs from all 12 fixed fits and three arms")
    pooled = {arm: summarize_fits([fixed[str(seed)][arm] for seed in legacy.SEEDS]) for arm in legacy.ARMS}
    return {"study": STUDY, "scope": "realized_first_order_original_generated_training_fixed_parameter_chart",
            "prospect_sha256": PROSPECT_SHA, "original_fit_lock_sha256": FIT_LOCK_SHA,
            "original_runner_sha256": legacy.RUNNER, "original_generator_sha256": legacy.GENERATOR,
            "original_selected_rates_sha256": legacy.SELECTION,
            "old_replay_sha256": PREVIOUS_REPLAY_SHA, "old_safe_aggregate_sha256": PREVIOUS_AGGREGATE_SHA,
            "implementation_sha256": sha(Path(__file__).read_bytes()), "torch_sources_sha256": TORCH_SOURCES,
            "torch": str(torch.__version__), "threads": torch.get_num_threads(), "optimizer_branch": "cpu_single_tensor",
            "held_roles_opened": False, "primary_updates_per_fit": STOP_STEP - START_STEP + 1,
            "total_primary_updates": sum(row["total_updates"] for row in pooled.values()),
            "full_original_aggregate_byte_exact": True, "original_checkpoints_byte_exact": unchanged["checkpoint_serialization_byte_exact"],
            "original_checkpoints_layout_and_tensor_exact": unchanged["checkpoint_tensor_and_layout_exact"],
            "native_steps_total": unchanged["total_native_updates"],
            "all_original_training_digests_exact": unchanged["training_panels_digest_exact"],
            "old_primary_preserved": unchanged["primary"],
            "multiplicative_box": [SCALE_LO, SCALE_HI], "roster": list(legacy.SEEDS),
            "by_arm": pooled, "fixed_fit_summaries": fixed,
            "paired_full_minus_controls": {arm: paired_terms(fixed, legacy.SEEDS, arm) for arm in legacy.ARMS[1:]}}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prospect", "previous-prospect", "previous-runner", "previous-primary", "previous-replay",
                 "runner", "generator", "selection", "archive", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = json_bytes(analyze(args))
    with args.out.open("xb") as stream:
        stream.write(result)
    args.out.chmod(0o600)
    print(sha(result))


if __name__ == "__main__":
    main()
