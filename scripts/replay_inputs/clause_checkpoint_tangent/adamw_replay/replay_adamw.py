"""Recover original covariance fit updates and compare Euclidean tangent directions."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch


PROSPECT = "99700f0c75f7b125f11db0b755786608c84fdfb906689e91501ff4d4686723b3"
RUNNER = "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d"
GENERATOR = "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110"
FIT_LOCK = "517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde"
SELECTION = "165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3"
SEEDS = tuple(range(731531, 731543))
ARMS = ("full", "frozen_factors", "direct_matrix")
AGES = (128, 512, 2048, 8192)
WINDOWS = dict(zip(("0_to_128", "128_to_512", "512_to_2048", "2048_to_8192"), AGES, strict=True))
RATE, DECAY, BATCH = .045, .001, 32
STUDY = "kam-generated-clause-covariance-adamw-trajectory-v1"


def require(test, detail):
    if not test:
        raise ValueError(detail)


def signed(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Frozen SHA-256 differs for {path.name}")
    return data


def load_module(path):
    code = signed(path, RUNNER)
    spec = importlib.util.spec_from_file_location("archived_clause_parameterization", path)
    require(spec is not None, "cannot resolve the pinned parameterization")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def mean(data):
    return math.fsum(data) / len(data)


def cosine(left, right):
    ln, rn = float(left.norm()), float(right.norm())
    return min(1., max(-1., float((left * right).sum()) / (ln * rn))) if ln and rn else None


def product(l, r, w):
    return l.T @ (w[:, None] * r)


def matrix(params):
    if "matrix" in params:
        return params["matrix"].clone()
    return product(params["left"], params["right"], params["out"])


def independent_matrix(params):
    if "matrix" in params:
        return params["matrix"].reshape(-1).clone().reshape_as(params["matrix"])
    left, right, out = (params[key] for key in ("left", "right", "out"))
    terms = left[:, :, None] * right[:, None, :]
    return (terms * out[:, None, None]).sum(dim=0)


def linear_terms(params, step):
    if "matrix" in params:
        return {"matrix": step["matrix"]}
    l, r, w = (params[key] for key in ("left", "right", "out"))
    dl, dr, dw = (step[key] for key in ("left", "right", "out"))
    return {"left": product(dl, r, w), "right": product(l, dr, w), "readout": product(l, r, dw)}


def higher_terms(params, step):
    l, r, w = (params[key] for key in ("left", "right", "out"))
    dl, dr, dw = (step[key] for key in ("left", "right", "out"))
    return {"left_right": product(dl, dr, w), "left_readout": product(dl, r, dw),
            "right_readout": product(l, dr, dw), "all_three": product(dl, dr, dw)}


def audit_close(value, independent, magnitudes, detail):
    error = float((value - independent).abs().max())
    cutoff = 128 * torch.finfo(torch.float64).eps * max(1., *magnitudes)
    require(math.isfinite(error) and error <= cutoff, detail)
    return error


@torch.no_grad()
def diagnose_step(old, new, grad, teacher, arm):
    before, after = matrix(old), matrix(new)
    actual = after - before
    matrix_error = max(
        audit_close(operand, independent_matrix(params), (float(operand.norm()),),
                    "the independent terminal effective contraction differs")
        for operand, params in ((before, old), (after, new))
    )
    prediction = -sum(linear_terms(old, grad).values())
    actual_norm, prediction_norm = float(actual.norm()), float(prediction.norm())
    result = {
        "euclidean_cosine": cosine(actual, prediction),
        "actual_frobenius": actual_norm,
        "euclidean_scaled_frobenius": RATE * prediction_norm,
        "actual_teacher_projection": float((actual * teacher).sum()),
        "euclidean_scaled_teacher_projection": RATE * float((prediction * teacher).sum()),
        "actual_teacher_cosine": cosine(actual, teacher),
        "euclidean_teacher_cosine": cosine(prediction, teacher),
        "independent_effective_matrix_max_abs_error": matrix_error,
        "actual_zero": not actual_norm,
        "euclidean_zero": not prediction_norm,
    }
    if arm == "full":
        moved = {key: new[key] - value for key, value in old.items()}
        linear = linear_terms(old, moved)
        higher = higher_terms(old, moved)
        first_order, residual = sum(linear.values()), sum(higher.values())
        closure = audit_close(actual, first_order + residual,
                              (float(before.norm()), float(after.norm()), float(first_order.norm()), float(residual.norm())),
                              "the seven-term effective update does not close")
        result.update({
            "finite_update_closure_max_abs_error": closure,
            "actual_linearized_step_cosine": cosine(actual, first_order),
            "linearized_step_frobenius": float(first_order.norm()),
            "higher_order_frobenius": float(residual.norm()),
            "higher_order_over_actual_norm": float(residual.norm()) / actual_norm if actual_norm else None,
            "linearized_step_teacher_projection": float((first_order * teacher).sum()),
            "higher_order_teacher_projection": float((residual * teacher).sum()),
        })
        for name, term in {**linear, **higher}.items():
            result[f"term_{name}_frobenius"] = float(term.norm())
            result[f"term_{name}_teacher_projection"] = float((term * teacher).sum())
    return result


class Recorder:
    """Capture original optimizer parameters and gradients without changing the step."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.pre_handle = optimizer.register_step_pre_hook(self.before_step)
        self.post_handle = optimizer.register_step_post_hook(self.after_step)
        self.old = self.grad = self.new = None

    def snapshot(self):
        values = {key: p.detach().double() for key, p in self.model.named_parameters()}
        require(all(bool(torch.isfinite(value).all()) for value in values.values()), "a parameter reached a nonfinite step")
        return values

    def before_step(self, optimizer, _args, _kwargs):
        require(optimizer is self.optimizer and self.old is self.grad is self.new is None, "unexpected repeated pre-step")
        self.old = self.snapshot()
        self.grad = {}
        for key, value in self.model.named_parameters():
            if value.requires_grad:
                require(value.grad is not None and value.grad.shape == value.shape and value.grad.dtype == torch.float32
                        and bool(torch.isfinite(value.grad).all()), "the original active native gradient is missing")
                self.grad[key] = value.grad.detach().double()
            else:
                require(value.grad is None, "a frozen factor accumulated a gradient")
                self.grad[key] = torch.zeros_like(self.old[key])

    def after_step(self, optimizer, _args, _kwargs):
        require(optimizer is self.optimizer and self.old is not None and self.new is None, "unexpected native post-step")
        self.new = self.snapshot()

    def consume(self):
        require(self.old is not None and self.grad is not None and self.new is not None,
                "the native optimizer step was not completely observed")
        triple = (self.old, self.new, self.grad)
        self.old = self.grad = self.new = None
        return triple

    def close(self):
        self.post_handle.remove()
        self.pre_handle.remove()


def layout(tensor):
    return tuple(tensor.shape), tensor.stride(), tensor.storage_offset(), tensor.layout, tensor.device, tensor.dtype


def match_state(actual, original):
    require(tuple(actual) == tuple(original), "archived checkpoint state key order differs")
    for key, left in actual.items():
        right = original[key]
        require(isinstance(right, torch.Tensor) and layout(left) == layout(right)
                and left.dtype == torch.float32 and bool(torch.isfinite(left).all() and torch.isfinite(right).all()),
                "archived FP32 checkpoint tensor layout differs")
        require(torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)),
                "archived FP32 checkpoint words differ")


def checkpoint(model, folder, filename, pin, temporary):
    reference = signed(folder / filename, pin)
    saved = torch.load(io.BytesIO(reference), map_location="cpu", weights_only=True)
    actual = model.state_dict()
    match_state(actual, saved)
    replay = temporary / filename
    torch.save(actual, replay)
    require(replay.read_bytes() == reference, "recreated checkpoint file bytes differ despite matching FP32 words")
    replay.unlink()


def summarize_window(steps):
    keys = tuple(steps[0])
    result = {}
    for key in keys:
        series = [item[key] for item in steps]
        if type(series[0]) is bool:
            result[key] = {"count": sum(series)}
        else:
            good = [v for v in series if v is not None]
            result[key] = {"defined_steps": len(good), "mean": mean(good) if good else None,
                           "min": min(good) if good else None, "max": max(good) if good else None}
    return {"updates": len(steps), "metrics": result}


def fold_metrics(fits, arm, window):
    items = [fits[str(seed)][arm]["windows"][window] for seed in SEEDS]
    result = {"fixed_fits": len(items), "updates_per_fit": items[0]["updates"],
              "total_updates": sum(row["updates"] for row in items), "metrics": {}}
    for key in items[0]["metrics"]:
        columns = [item["metrics"][key] for item in items]
        if "count" in columns[0]:
            result["metrics"][key] = {"total": sum(v["count"] for v in columns)}
        else:
            measured = [v["mean"] for v in columns if v["mean"] is not None]
            result["metrics"][key] = {
                "defined_steps": sum(v["defined_steps"] for v in columns),
                "defined_fits": len(measured), "fixed_fit_mean": mean(measured) if measured else None,
                "min_fit_mean": min(measured) if measured else None,
                "max_fit_mean": max(measured) if measured else None,
                "min_step": min((v["min"] for v in columns if v["min"] is not None), default=None),
                "max_step": max((v["max"] for v in columns if v["max"] is not None), default=None),
            }
    return result


def read_lock(args, parameterization, reference, selected):
    lock = json.loads(signed(args.archive / "fit-lock.json", FIT_LOCK))
    configs = parameterization.config_grid(selected)
    expected_names = {parameterization.name(seed, arm, rate, age)
                      for seed in SEEDS for arm, rate in configs for age in AGES}
    require(lock["study"] == parameterization.STUDY and lock["phase"] == "main-fit"
            and lock["implementation_sha256"] == RUNNER and lock["reference_runner_sha256"] == GENERATOR
            and lock["selection_sha256"] == SELECTION and lock["torch_version"] == str(torch.__version__)
            and lock["protocol_sha256"] == parameterization.PROTOCOL_SHA256 and lock["threads"] == torch.get_num_threads()
            and lock["seeds"] == list(SEEDS) and lock["ages"] == list(AGES)
            and lock["configs"] == [[arm, rate] for arm, rate in configs]
            and set(lock["checkpoints_sha256"]) == expected_names and set(lock["fits"]) == set(map(str, SEEDS))
            and reference.BATCH == BATCH and reference.TRAIN_FAMILIES == AGES[-1]
            and parameterization.WEIGHT_DECAY == DECAY and parameterization.MAIN_SEEDS == SEEDS
            and parameterization.ARMS == ARMS, "archived fit identity or checkpoint roster differs")
    return lock


def run_fit(parameterization, reference, family, teacher, lock, seed, arm, archive, temporary):
    model = parameterization.new_model(reference, arm, seed)
    fit = lock["fits"][str(seed)]
    require(reference.tensor_digest(*model.parameters()) == fit["initial_states_sha256"][arm]
            and parameterization.model_counts(model) == fit["parameter_counts"][arm], "paired initializer changed")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=RATE, weight_decay=DECAY)
    observer = Recorder(model, optimizer)
    window_rows, verified = defaultdict(list), []
    try:
        for start in range(0, reference.TRAIN_FAMILIES, BATCH):
            stop = start + BATCH
            parameterization.train_one(reference, model, optimizer, family.take(slice(start, stop)))
            old, new, grad = observer.consume()
            if arm == "frozen_factors":
                require(torch.equal(old["left"], new["left"]) and torch.equal(old["right"], new["right"]),
                        "a supposedly frozen native factor changed")
            window = next(label for label, end in WINDOWS.items() if stop <= end)
            window_rows[window].append(diagnose_step(old, new, grad, teacher, arm))
            if stop in AGES:
                filename = parameterization.name(seed, arm, RATE, stop)
                checkpoint(model, archive, filename, lock["checkpoints_sha256"][filename], temporary)
                verified.append(stop)
    finally:
        observer.close()
    require(tuple(verified) == AGES and set(window_rows) == set(WINDOWS),
            "replayed fit lacks a fixed exposure checkpoint or complete update window")
    return {"windows": {name: summarize_window(rows) for name, rows in window_rows.items()},
            "checkpoint_file_and_tensor_replayed_at": verified}


def primary_summary(fits, pooled):
    primary = "128_to_512"
    values = {arm: [fits[str(seed)][arm]["windows"][primary]["metrics"]["euclidean_cosine"]["mean"]
                    for seed in SEEDS] for arm in ARMS}
    paired = {}
    for control in ("frozen_factors", "direct_matrix"):
        differences = [full - comparator for full, comparator in zip(values["full"], values[control], strict=True)
                       if full is not None and comparator is not None]
        paired[control] = {"pairs": len(differences), "mean": mean(differences) if differences else None,
                           "min": min(differences, default=None), "max": max(differences, default=None),
                           "positive": sum(v > 0 for v in differences), "negative": sum(v < 0 for v in differences)}
    return {"before_at_least": 128, "after_at_most": 512, "updates_per_fit": 12,
            "quantity": "cosine(actual_effective_adamw_step, negative_euclidean_gradient_pushforward)",
            "arms": {arm: pooled[arm][primary]["metrics"]["euclidean_cosine"] for arm in ARMS},
            "full_minus_each_control": paired}


def replay(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    signed(args.prospect, PROSPECT)
    signed(args.generator, GENERATOR)
    parameterization = load_module(args.runner)
    reference = parameterization.parent_runner(args.generator)
    selected = parameterization.open_selection(reference, args.selection, SELECTION)
    require(selected == dict.fromkeys(ARMS, RATE), "the independently selected rates differ")
    lock = read_lock(args, parameterization, reference, selected)
    latent = reference.directions()
    require(reference.tensor_digest(latent) == lock["latent_sha256"], "latent teacher identity changed")
    a, b = (vec.double() / vec.double().norm() for vec in latent)
    teacher = a[:, None] * b[None, :]
    fits = {}
    with TemporaryDirectory(prefix=".checkpoint-words-", dir=args.out.parent) as work:
        for seed in SEEDS:
            family = reference.make_panel(seed, "kam-generated-covariance-parameterization-v1:main-fit:train",
                                          reference.TRAIN_LENGTHS, reference.TRAIN_FAMILIES, latent, train=True)
            require(family.digest() == lock["fits"][str(seed)]["train_panel_sha256"],
                    "original generated training-family digest differs")
            fits[str(seed)] = {arm: run_fit(parameterization, reference, family, teacher, lock, seed, arm,
                                           args.archive, Path(work)) for arm in ARMS}
    pooled = {arm: {window: fold_metrics(fits, arm, window) for window in WINDOWS} for arm in ARMS}
    return {"study": STUDY, "prospect_sha256": PROSPECT, "fit_lock_sha256": FIT_LOCK,
            "parameterization_runner_sha256": RUNNER, "generator_sha256": GENERATOR,
            "selection_sha256": SELECTION, "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime": {"torch": str(torch.__version__), "threads": torch.get_num_threads(), "batch": BATCH,
                        "rate": RATE, "weight_decay": DECAY, "device": "cpu"},
            "fixed_seeds": list(SEEDS), "held_roles_opened": False, "training_panels_digest_exact": len(fits),
            "checkpoint_tensor_and_layout_exact": sum(len(fit[arm]["checkpoint_file_and_tensor_replayed_at"])
                                                       for fit in fits.values() for arm in ARMS),
            "checkpoint_serialization_byte_exact": sum(len(fit[arm]["checkpoint_file_and_tensor_replayed_at"])
                                                        for fit in fits.values() for arm in ARMS),
            "total_native_updates": len(SEEDS) * len(ARMS) * AGES[-1] // BATCH,
            "fixed_fit_windows": fits, "pooled_fixed_fit_windows": pooled, "primary": primary_summary(fits, pooled),
            "scope": "original generated training trajectory and Euclidean differential in archived coordinates"}


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("prospect", "runner", "generator", "selection", "archive", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    result = replay(args)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with args.out.open("xb") as stream:
        stream.write(encoded)
    print(sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
