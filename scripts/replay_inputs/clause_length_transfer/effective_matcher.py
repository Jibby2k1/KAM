"""Basis-invariant diagnostics for a sealed generated covariance matcher."""

from argparse import ArgumentParser
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

STUDY = "kam-clause-length-effective-matcher-v1"
ANALYSIS_PROTOCOL_SHA256 = "f999cc83e9b0a34cccd41443cec8e5dcd1ffc6d7973cb5c5448f4a9f1c197b6b"
RUNNER_SHA256 = "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110"
COMPONENTS = ("teacher", "left_teacher_right_nuisance", "left_nuisance_right_teacher", "joint_nuisance")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def pinned_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Pinned SHA-256 differs for {path.name}")
    return data


def import_runner(path, expected):
    pinned_bytes(path, expected)
    spec = importlib.util.spec_from_file_location("sealed_clause_length_runner", path)
    require(spec is not None and spec.loader is not None, "Cannot import pinned runner")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def effective_matrix(left, right, output):
    """Return M in shared input coordinates, independently of factor naming."""
    require(left.ndim == right.ndim == 2 and output.ndim == 1 and len(left) == len(right) == len(output),
            "Invalid paired-factor shapes")
    return (left.to(torch.float64).T * output.to(torch.float64)) @ right.to(torch.float64)


def lexsort(rows):
    indices = torch.arange(rows.shape[1], device=rows.device).expand(rows.shape[0], -1)
    for coordinate in range(rows.shape[-1] - 1, -1, -1):
        ordered = rows[:, :, coordinate].gather(1, indices).argsort(dim=1, stable=True)
        indices = indices.gather(1, ordered)
    return rows.gather(1, indices[:, :, None].expand_as(rows))


def interactions(layout, valid):
    """Return D = sum_i x_i(y_i^left-y_i^right)^T / sqrt(n)."""
    require(layout.ndim == 4 and layout.shape[1] == 2 and layout.shape[-1] % 2 == 0
            and valid.ndim == 2 and valid.dtype == torch.bool
            and valid.shape == (layout.shape[0], layout.shape[2]) and bool(valid.any(dim=-1).all())
            and bool(torch.isfinite(layout).all()), "Invalid paired candidate layouts")
    values = layout.to(torch.float64).masked_fill(~valid[:, None, :, None], 0.)
    x0, y0 = values[:, 0].chunk(2, dim=-1)
    x1, y1 = values[:, 1].chunk(2, dim=-1)
    require(torch.equal(x0, x1), "Candidate A bags do not have a common indexed presentation")
    require(torch.equal(lexsort(y0), lexsort(y1)), "Candidate B bags differ")
    return x0.transpose(1, 2) @ (y0 - y1) / valid.sum(dim=-1).to(torch.float64).sqrt()[:, None, None]


def project(matrix, directions):
    require(directions.shape == (2, matrix.shape[0]) and matrix.shape[0] == matrix.shape[1]
            and bool((directions.norm(dim=-1) > 0).all()), "Invalid teacher directions")
    left, right = F.normalize(directions.to(torch.float64), dim=-1)
    teacher_left, teacher_right = torch.outer(left, left), torch.outer(right, right)
    identity = torch.eye(matrix.shape[0], dtype=torch.float64, device=matrix.device)
    noise_left, noise_right = identity - teacher_left, identity - teacher_right
    terms = torch.stack(tuple(a @ matrix @ b for a, b in ((teacher_left, teacher_right), (teacher_left, noise_right),
                                                          (noise_left, teacher_right), (noise_left, noise_right))))
    return torch.outer(left, right), terms


def dictionary_summary(left, right):
    atoms = (left.to(torch.float64)[:, :, None] * right.to(torch.float64)[:, None, :]).flatten(1).T
    singular = torch.linalg.svdvals(atoms)
    tolerance = float(singular[0]) * max(atoms.shape) * torch.finfo(torch.float64).eps
    rank = int((singular > tolerance).sum())
    condition = float(singular[0] / singular[-1]) if rank == atoms.shape[0] else None
    return {"effective_entries": atoms.shape[0], "factor_atoms": atoms.shape[1], "numerical_rank": rank,
            "absolute_rank_tolerance": tolerance, "singular_values": singular.tolist(),
            "smallest_to_largest_singular_ratio": float(singular[-1] / singular[0]) if singular[0] > 0 else None,
            "condition_if_full_row_rank": condition}


@torch.no_grad()
def frozen_geometry(model, directions):
    matrix = effective_matrix(model.left, model.right, model.out)
    teacher, pieces = project(matrix, directions)
    amplitude = float((matrix * teacher).sum())
    energy = float(matrix.square().sum())
    part_energy = pieces.square().sum(dim=(1, 2))
    return matrix, pieces, {"effective_frobenius_norm": energy**.5, "teacher_coefficient": amplitude,
                            "signed_teacher_cosine": amplitude / energy**.5 if energy > 0 else None,
                            "component_frobenius_energy_fractions": {
                                name: float(part / energy) if energy > 0 else None
                                for name, part in zip(COMPONENTS, part_energy, strict=True)},
                            "effective_matcher_singular_values": torch.linalg.svdvals(matrix).tolist(),
                            "dictionary": dictionary_summary(model.left, model.right)}


def perturbation_radius(margins, tensors):
    """Radius over all Frobenius perturbations of M, holding stock and D fixed."""
    bank_norm = torch.linalg.vector_norm(tensors.flatten(1), dim=1)
    correct = margins > 0
    finite = correct & (bank_norm > 0)
    uncorrect = ~correct
    return margins[finite] / bank_norm[finite], int(uncorrect.sum()), int((correct & ~finite).sum())


def summary(values):
    if not len(values):
        return {"count": 0, "mean": None, "rms": None, "median": None, "q10": None, "q90": None}
    ordered = torch.quantile(values, torch.tensor([.10, .50, .90], dtype=torch.float64), interpolation="linear")
    return {"count": len(values), "mean": float(values.mean()), "rms": float(values.square().mean().sqrt()),
            "median": float(ordered[1]), "q10": float(ordered[0]), "q90": float(ordered[2])}


@torch.no_grad()
def native_margins(runner, model, panel):
    """Preserve the registered strict scorer's FP32 128-family forward batches."""
    scores = []
    for start in range(0, len(panel.target), 128):
        batch = panel.take(slice(start, start + 128))
        margins = (runner.margins(model, batch, batch.values), runner.margins(model, batch, batch.relabeled_values()))
        scores.append(torch.stack(margins, dim=-1).double())
    return torch.cat(scores)


def empirical(runner, model, matrix, pieces, exchanged, panel, interactions_by_layout):
    direct = native_margins(runner, model, panel)
    target, stock = panel.target.double(), panel.stock.double()
    reconstructed, teacher, exchange_scores, contributions = [], [], [], []
    for terms in interactions_by_layout:
        predicted_parts = target[:, None] * (terms[:, None] * pieces[None]).sum(dim=(-2, -1))
        reconstructed.append(target * (stock + (terms * matrix).sum(dim=(-2, -1))))
        teacher.append(target * stock + predicted_parts[:, 0])
        exchange_scores.append(target * (stock + (terms * exchanged).sum(dim=(-2, -1))))
        contributions.append(predicted_parts)
    reconstructed, teacher, exchange_scores = (torch.stack(values, dim=-1)
                                                 for values in (reconstructed, teacher, exchange_scores))
    require(all(bool(torch.isfinite(value).all()) for value in (direct, reconstructed, teacher, exchange_scores)),
            "Nonfinite native or reconstructed diagnostic margin")
    lengths = sorted(set(panel.length.tolist()))
    groups = {"pooled": torch.ones(len(stock), dtype=torch.bool), **{str(n): panel.length == n for n in lengths}}
    output = {}
    for group, rows in groups.items():
        native, rebuilt, teacher_only, exchange = (value[rows] for value in (direct, reconstructed, teacher, exchange_scores))
        strict_native, strict_rebuilt, strict_teacher, strict_exchange = ((values > 0).all(dim=-1)
                                                                         for values in (native, rebuilt, teacher_only, exchange))
        parts = contributions[0][rows]
        nuisance = parts[:, 1:].sum(dim=-1)
        branch = parts.sum(dim=-1)
        stock_signed = (target * stock)[rows]
        canonical = interactions_by_layout[0][rows]
        radii, incorrect, infinite = perturbation_radius(rebuilt[:, 0], canonical)
        errors = (native - rebuilt).abs()
        output[group] = {
            "families": int(rows.sum()), "layout_margin_words": native.numel(),
            "native_strict_correct": int(strict_native.sum()), "fp64_reconstructed_strict_correct": int(strict_rebuilt.sum()),
            "strict_decision_agreement": int((strict_native == strict_rebuilt).sum()),
            "layout_decision_agreement": int(((native > 0) == (rebuilt > 0)).sum()),
            "maximum_native_fp64_absolute_margin_difference": float(errors.max()),
            "mean_native_fp64_absolute_margin_difference": float(errors.mean()),
            "maximum_relabel_fp64_interaction_difference": float((canonical - interactions_by_layout[1][rows]).abs().max()),
            "teacher_projection_strict_correct_same_stock": int(strict_teacher.sum()),
            "initial_factors_same_readout_strict_correct_same_stock": int(strict_exchange.sum()),
            "stock_only_strict_correct": int((stock_signed > 0).sum()),
            "signed_stock_margin": summary(stock_signed),
            "signed_branch_margin": summary(branch),
            "signed_component_margins": {part: summary(parts[:, i]) for i, part in enumerate(COMPONENTS)},
            "signed_sum_of_nuisance_margins": summary(nuisance),
            "twice_mean_teacher_times_nuisance": float(2 * (parts[:, 0] * nuisance).mean()),
            "twice_mean_stock_times_branch": float(2 * (stock_signed * branch).mean()),
            "canonical_frobenius_radius": {"positive_finite": summary(radii), "zero_at_incorrect_or_tied": incorrect,
                                           "infinite_with_zero_interaction": infinite}}
    return output


def run_analysis(runner, fit_root, replay_root, fit_pin):
    # Both physically distinct locks and all declared checkpoint bytes authenticate before construction.
    require(fit_root.resolve() != replay_root.resolve(), "Primary and replay fit roots must differ")
    latent, models = runner.open_fit(fit_root, fit_pin)
    replay_latent, _ = runner.open_fit(replay_root, fit_pin)
    require(torch.equal(latent, replay_latent), "Primary and replay latent directions differ")
    splits = {"seen": ("effective-matcher-v1:held-seen", runner.TRAIN_LENGTHS),
              "unseen": ("effective-matcher-v1:held-unseen", runner.SHIFTED_LENGTHS)}
    by_fit = {}
    with torch.no_grad():
        for seed in runner.SEEDS:
            initial = runner.new_model("covariance", seed)
            fit = {"initial_dictionary": dictionary_summary(initial.left, initial.right), "ages": {}}
            panels = {}
            for role, (namespace, lengths) in splits.items():
                panel = runner.make_panel(seed, namespace, lengths, runner.HELD_PER_LENGTH, latent, train=False)
                terms = (interactions(panel.values, panel.valid), interactions(panel.relabeled_values(), panel.valid))
                panels[role] = (panel, terms)
            for age in (0, *runner.AGES):
                model = initial if age == 0 else models[(seed, "covariance", age)]
                matrix, pieces, metrics = frozen_geometry(model, latent)
                exchanged = effective_matrix(initial.left, initial.right, model.out)
                fit["ages"][str(age)] = {"matrix_geometry": metrics,
                                         "absolute_frobenius_change_under_initial_factor_exchange": float((matrix - exchanged).norm()),
                                         "empirical": {role: empirical(runner, model, matrix, pieces, exchanged, panel, terms)
                                                       for role, (panel, terms) in panels.items()}}
            by_fit[str(seed)] = fit
    return by_fit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--replay-checkpoints", type=Path, required=True)
    parser.add_argument("--fit-lock-sha256", required=True)
    parser.add_argument("--analysis-protocol", type=Path, required=True)
    parser.add_argument("--analysis-protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and args.analysis_protocol_sha256 == ANALYSIS_PROTOCOL_SHA256,
            "Need fresh output and the frozen diagnostic protocol")
    pinned_bytes(args.analysis_protocol, ANALYSIS_PROTOCOL_SHA256)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = import_runner(args.runner, RUNNER_SHA256)
    fits = run_analysis(runner, args.checkpoints, args.replay_checkpoints, args.fit_lock_sha256)
    result = {"study": STUDY, "analysis_protocol_sha256": args.analysis_protocol_sha256,
              "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "runner_sha256": RUNNER_SHA256, "both_fit_locks_sha256": args.fit_lock_sha256,
              "scope": "frozen covariance matcher over generated inputs",
              "diagnostic_roles": {"seen": list(runner.TRAIN_LENGTHS), "unseen": list(runner.SHIFTED_LENGTHS)},
              "families_per_fit_and_length": runner.HELD_PER_LENGTH, "quantiles": [.10, .50, .90],
              "numerical_rank_rule": "sigma > largest sigma times max(matrix shape) times float64 machine epsilon",
              "factor_exchange_scope": "original same-seed factors with fixed current readout; no refit or gauge alignment",
              "radius_scope": "canonical layout, fixed observed family and stock; minimal unrestricted Frobenius change",
              "by_fit": fits}
    print(runner.write_json(args.output, result, 0o600))


if __name__ == "__main__":
    main()
