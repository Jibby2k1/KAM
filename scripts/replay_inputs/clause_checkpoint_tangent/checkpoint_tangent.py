"""Compare the local covariance matcher tangents of archived generated fits."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


PROSPECT = "1db950fd98797f39d369e2c5eefc45d18cf85bcef1e12d9c2ae1dc20064ac519"
RUNNER = "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d"
GENERATOR = "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110"
FIT_LOCK = "517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde"
SELECTION = "165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3"
SEEDS = tuple(range(731531, 731543))
AGES = (0, 128, 512, 2048, 8192)
ARMS = ("full", "frozen_factors", "direct_matrix")
RATES = (.045, .015)
AXES = ("teacher", "left_only", "right_only", "neither")
STUDY = "kam-generated-clause-covariance-checkpoint-tangent-v1"
DRAWS, BOOTSTRAP_SEED = 20_000, 739561


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signed(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Input differs from its frozen authority: {path.name}")
    return data


def import_pinned(path, expected):
    code = signed(path, expected)
    spec = importlib.util.spec_from_file_location("retained_parameterization", path)
    require(spec is not None, "the pinned parameterization runner cannot be imported")
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    exec(compile(code, str(path), "exec"), result.__dict__)
    return result


def matcher(left, right, readout):
    return left.T @ (readout[:, None] * right)


def operator_parts(left, right, readout, *, fit_factors):
    n, dim = left.shape
    require(left.dtype == right.dtype == readout.dtype == torch.float64
            and left.device.type == right.device.type == readout.device.type == "cpu"
            and right.shape == (n, dim) and readout.shape == (n,)
            and all(bool(torch.isfinite(v).all()) for v in (left, right, readout)),
            "expected compatible finite FP64 factor banks on CPU")
    basis = left[:, :, None] * right[:, None, :]
    basis = basis.flatten(start_dim=1).T
    terms = {"readout": basis @ basis.T}
    if fit_factors:
        eye = torch.eye(dim, dtype=torch.float64)
        weighted_left = left * readout[:, None]
        weighted_right = right * readout[:, None]
        terms["left_factor"] = torch.kron(eye, weighted_right.T @ weighted_right)
        terms["right_factor"] = torch.kron(weighted_left.T @ weighted_left, eye)
    return terms


def teacher_geometry(l, r):
    require(l.ndim == r.ndim == 1 and l.shape == r.shape and l.dtype == r.dtype == torch.float64
            and bool(torch.isfinite(l).all() and torch.isfinite(r).all())
            and float(l.norm()) > 0 and float(r.norm()) > 0, "expected finite nonzero latent directions")
    l, r = l / l.norm(), r / r.norm()
    teacher = (l[:, None] * r[None, :]).reshape(-1)
    left, right = l[:, None] * l[None, :], r[:, None] * r[None, :]
    eye = torch.eye(len(l), dtype=torch.float64)
    return teacher, dict(zip(AXES, (
        torch.kron(left, right),
        torch.kron(left, eye - right),
        torch.kron(eye - left, right),
        torch.kron(eye - left, eye - right),
    ), strict=True))


def summarize(matrix, geometry):
    teacher, projectors = geometry
    d = len(teacher)
    require(matrix.shape == (d, d) and bool(torch.isfinite(matrix).all()), "nonfinite or malformed tangent")
    raw_norm = float(matrix.abs().max())
    eps = torch.finfo(torch.float64).eps
    tolerance = 128 * eps * max(raw_norm, 1.)
    require(float((matrix - matrix.T).abs().max()) <= tolerance, "tangent is asymmetric beyond roundoff")
    total = float(matrix.trace())
    if total == 0.:
        require(not bool(matrix.any()), "nonzero tangent without positive trace")
        return {"trace": 0., "teacher_response": 0., "enrichment": None, "positive_numerical_rank": 0,
                "eigenvalue_cutoff": 0., "effective_rank": None, "teacher_leakage_fraction": None,
                "projected_traces": dict.fromkeys(AXES, 0.), "projected_trace_fractions": dict.fromkeys(AXES)}
    eigs = torch.linalg.eigvalsh(matrix)
    require(total > 0. and float(eigs[0]) >= -tolerance, "tangent lost positive semidefiniteness")
    cutoff = d * eps * float(eigs[-1])
    resolved = eigs[eigs > cutoff]
    probs = resolved / resolved.sum()
    effective_rank = math.exp(float(-(probs * probs.log()).sum()))
    pushed = matrix @ teacher
    direction = float(teacher @ pushed)
    traces = {axis: float((projector * matrix).sum()) for axis, projector in projectors.items()}
    require(abs(math.fsum(traces.values()) - total) <= d * tolerance
            and abs(traces["teacher"] - direction) <= d * tolerance
            and min(traces.values()) >= -d * tolerance, "orthogonal tangent trace decomposition did not close")
    norm = float(pushed.norm())
    leakage = float((pushed - direction * teacher).norm()) / norm if norm else None
    return {"trace": total, "teacher_response": direction, "enrichment": d * direction / total,
            "positive_numerical_rank": int(len(resolved)), "eigenvalue_cutoff": cutoff, "effective_rank": effective_rank,
            "teacher_leakage_fraction": leakage, "projected_traces": traces,
            "projected_trace_fractions": {axis: trace / total for axis, trace in traces.items()}}


def total_operator(terms):
    return sum(terms.values())


def inspect_model(arm, model, geometry):
    if arm == "direct_matrix":
        require(model.matrix.shape == (4, 4) and bool(torch.isfinite(model.matrix).all()),
                "direct checkpoint does not have 16 finite matrix parameters")
        direct = summarize(torch.eye(16, dtype=torch.float64), geometry)
        require(abs(direct["enrichment"] - 1.) <= 2e-15
                and direct["positive_numerical_rank"] == 16 and direct["teacher_leakage_fraction"] <= 2e-15,
                "direct isotropic control changed")
        return {"total": direct}
    left, right, out = (value.detach().double() for value in (model.left, model.right, model.out))
    require(left.shape == right.shape == (30, 4) and out.shape == (30,), "trained factor shapes changed")
    parts = operator_parts(left, right, out, fit_factors=arm == "full")
    return {"total": summarize(total_operator(parts), geometry),
            **{key: summarize(term, geometry) for key, term in parts.items()}}


def mean(values):
    return math.fsum(values) / len(values)


def group(values):
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def describe_difference(pairs):
    return {**group(pairs), "positive": sum(v > 0. for v in pairs), "negative": sum(v < 0. for v in pairs),
            "ties": sum(v == 0. for v in pairs), "by_fixed_fit": dict(zip(map(str, SEEDS), pairs, strict=True))}


def pool(cases):
    curves, comparisons = {}, {}
    for rate in RATES:
        key = format(rate, ".3f")
        curves[key], comparisons[key] = {}, {}
        for age in AGES:
            current = [cases[key][str(seed)][str(age)] for seed in SEEDS]
            curves[key][str(age)] = {}
            for arm in ARMS:
                curves[key][str(age)][arm] = {
                    operator: {metric: group([row[arm][operator][metric] for row in current])
                               for metric in ("enrichment", "trace", "effective_rank")
                               if all(row[arm][operator][metric] is not None for row in current)}
                    for operator in current[0][arm]
                }
            full = [cell["full"]["total"]["enrichment"] for cell in current]
            readout_only = [cell["full"]["readout"]["enrichment"] for cell in current]
            frozen = [cell["frozen_factors"]["total"]["enrichment"] for cell in current]
            raw = [a - b for a, b in zip(full, frozen, strict=True)]
            basis_drift = [a - b for a, b in zip(readout_only, frozen, strict=True)]
            live_factor = [a - b for a, b in zip(full, readout_only, strict=True)]
            closure = max(abs(r - (b + f)) for r, b, f in zip(raw, basis_drift, live_factor, strict=True))
            require(closure <= 2e-14, "paired normalized enrichment decomposition does not close")
            comparisons[key][str(age)] = {
                "full_minus_frozen": describe_difference(raw),
                "full_readout_minus_frozen": describe_difference(basis_drift),
                "full_minus_its_readout": describe_difference(live_factor),
                "max_fit_absolute_closure_error": closure,
            }
    return curves, comparisons


def primary_result(comparisons):
    contrast = comparisons["0.045"]["512"]["full_minus_frozen"]
    values = np.asarray([contrast["by_fixed_fit"][str(seed)] for seed in SEEDS], dtype=np.float64)
    sample = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(0, len(SEEDS), size=(DRAWS, len(SEEDS)))
    interval = np.quantile(values[sample].mean(axis=1), [.025, .975], method="linear").tolist()
    return {**contrast, "age_labels": 512, "rate": .045, "interval95_fixed_fit_resampling_descriptive": interval,
            "practical_mean_minimum": .25, "positive_seed_minimum": 10,
            "screen_positive": contrast["mean"] >= .25 and contrast["positive"] >= 10}


@torch.no_grad()
def archived_analysis(args):
    signed(args.prospect, PROSPECT)
    signed(args.generator, GENERATOR)
    parameterization = import_pinned(args.runner, RUNNER)
    reference = parameterization.parent_runner(args.generator)
    selected = parameterization.open_selection(reference, args.selection, SELECTION)
    require(selected == dict.fromkeys(ARMS, .045), "selected optimizer rates changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    latent, models, _ = parameterization.open_fit(reference, args.archive, FIT_LOCK, "main-fit", SEEDS,
                                                  parameterization.config_grid(selected), SELECTION)
    teacher = teacher_geometry(latent[0].double(), latent[1].double())
    cases = {format(rate, ".3f"): {} for rate in RATES}
    for rate, seed in product(RATES, SEEDS):
        age_cells = {}
        for age in AGES:
            cell = {}
            for arm in ARMS:
                model = (parameterization.new_model(reference, arm, seed) if age == 0
                         else models[seed, arm, rate, age])
                cell[arm] = inspect_model(arm, model, teacher)
            if not age:
                require(cell["full"]["total"] == cell["frozen_factors"]["total"]
                        and cell["full"]["left_factor"]["trace"] == 0
                        and cell["full"]["right_factor"]["trace"] == 0, "full/frozen zero-readout start changed")
            age_cells[str(age)] = cell
        cases[format(rate, ".3f")][str(seed)] = age_cells
    curves, all_pairs = pool(cases)
    return {"study": STUDY, "prospect_sha256": PROSPECT, "fit_lock_sha256": FIT_LOCK,
            "selected_rates_sha256": SELECTION, "runner_sha256": RUNNER, "generator_sha256": GENERATOR,
            "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": str(torch.__version__), "threads": torch.get_num_threads(),
            "scope": "checkpoint-only Euclidean factor-coordinate tangent on generated training trajectories",
            "held_roles_opened": False, "examples_scored": 0, "optimizer_steps_taken": 0,
            "fixed_seeds": list(SEEDS), "ages_distinct_labels": list(AGES), "rates": list(RATES),
            "archived_checkpoints_checked": len(models), "represented_matrix_dimension": 16,
            "interval": {"draws": DRAWS, "seed": BOOTSTRAP_SEED, "algorithm": "PCG64", "unit": "whole fixed seed-pair"},
            "primary": primary_result(all_pairs), "paired_comparisons": all_pairs, "curves": curves,
            "fixed_fit_geometry": cases}


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("prospect", "runner", "generator", "selection", "archive", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    result = archived_analysis(args)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with args.out.open("xb") as stream:
        stream.write(encoded)
    print(sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
