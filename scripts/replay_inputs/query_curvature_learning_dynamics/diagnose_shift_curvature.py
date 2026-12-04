"""Describe mixed curvature in the sealed generated query-head trajectories."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

import run as locked


STUDY = "kam-query-curvature-shift-diagnostic-v1"
ARCHIVE_SHA256 = "650218f6baf7185bdab1d44de72e790ddf5a7b949cd36cf5aa66bd18a2eb0f0c"
SOURCE_SHA256 = "d3c1eda1e3850e0929cbdc8c5b3877964ea4c944c2a6d016e2cf9def3b58284a"
FRESH_CELLS = ((.45, .65), (.65, .45), (1.20, 1.55), (1.55, 1.20), (2.10, 2.35), (2.35, 2.10))
FRESH_SHIFTS = (0., .42, .84, 1.68)
FRESH_REPEATS, FRESH_STREAM = 24, 79121
EPS = 1e-12
SIGNS = np.array((1., -1., -1., 1.))


def transition():
    lo, hi = 0., 2.
    for _ in range(60):
        middle = (lo + hi) / 2
        if middle * np.tanh(middle) < 1:
            lo = middle
        else:
            hi = middle
    return lo + hi


def even(value, mode):
    return value * np.tanh(value / 2) if mode == "silu" else value**2 / 2


def first(value):
    half = value / 2
    return np.tanh(half) + half / np.cosh(half)**2


def second(value):
    half = value / 2
    return (1 - half * np.tanh(half)) / np.cosh(half)**2


def contrast(shift, p, q, mode):
    corners = shift[:, None, :] + locked.SIGNS[None, :, 0, None] * p[:, None, :] + (
        locked.SIGNS[None, :, 1, None] * q[:, None, :])
    mixed = (even(corners, mode) * SIGNS[None, :, None]).mean(axis=1)
    return corners, mixed


def positive_average(shift, p, q, root, live):
    """Integrate the positive part exactly across the three density pieces."""
    large = np.maximum(np.abs(p), np.abs(q))
    small = np.minimum(np.abs(p), np.abs(q))
    outer, inner = large + small, large - small
    scale = 1 / (4 * np.where(live, large * small, 1))
    middle = 1 / (2 * np.where(live, large, 1))

    def segment(lo, hi, slope, intercept):
        lo = np.maximum(lo, -root - shift)
        hi = np.minimum(hi, root - shift)

        def primitive(x):
            return (slope * x + intercept) * first(shift + x) - slope * even(shift + x, "silu")

        return np.where(live & (lo < hi), primitive(hi) - primitive(lo), 0)

    return (segment(-outer, -inner, scale, outer * scale) + segment(-inner, inner, 0, middle)
            + segment(inner, outer, -scale, outer * scale))


def algebra_check():
    shifts = np.array([0., .7, -2., 3.4, 9.])[:, None]
    first_offset = np.array([.3, -1., .5, .19, .85])[:, None]
    second_offset = np.array([.9, .4, -.8, .22, -.51])[:, None]
    _, observed = contrast(shifts, first_offset, second_offset, "silu")
    points, weights = np.polynomial.legendre.leggauss(32)
    translated = shifts[:, :, None, None] + first_offset[:, :, None, None] * points[None, None, :, None] + (
        second_offset[:, :, None, None] * points[None, None, None, :])
    integrated = first_offset * second_offset * (
        second(translated) * weights[None, None, :, None] * weights[None, None, None, :]).sum(axis=(2, 3)) / 4
    if not np.allclose(integrated, observed, rtol=0, atol=2e-14):
        raise AssertionError("mixed contrast and integral disagree")
    _, quadratic = contrast(shifts, first_offset, second_offset, "quadratic")
    if not np.allclose(quadratic, first_offset * second_offset, rtol=0, atol=2e-14):
        raise AssertionError("quadratic mixed contrast unexpectedly depends on shift")
    root = transition()
    positive = positive_average(shifts, first_offset, second_offset, root, np.ones_like(first_offset, dtype=bool))
    # Independent single-dimension quadrature explicitly clips each density ramp.
    for row, value in enumerate(positive.ravel()):
        z, p, q = shifts[row, 0], abs(first_offset[row, 0]), abs(second_offset[row, 0])
        bounds = sorted((-p - q, -abs(p - q), abs(p - q), p + q))
        check = 0.
        for left, right in zip(bounds[:-1], bounds[1:], strict=True):
            a, b = max(left, -root - z), min(right, root - z)
            if b > a:
                samples = (a + b) / 2 + (b - a) / 2 * points
                density = np.minimum(2 * min(p, q), p + q - np.abs(samples)) / (4 * p * q)
                check += (b - a) / 2 * np.sum(weights * density * second(z + samples))
        if abs(value - check) > 2e-14:
            raise AssertionError("clipped positive-part primitive did not reproduce quadrature")
    if not second(root - 1e-5) > 0 > second(root + 1e-5):
        raise AssertionError("curvature inflection direction does not match the theorem")
    return float(np.max(np.abs(observed - integrated)))


def load_archived(path):
    if locked.digest(path) != ARCHIVE_SHA256 or locked.digest(Path(locked.__file__)) != SOURCE_SHA256:
        raise ValueError("diagnostic requires the exact public trajectory and original generator source")
    result = json.loads(path.read_bytes())
    if (result["study"] != locked.SCHEMA or tuple(result["ages"]) != locked.AGES
            or tuple(result["seeds"]) != locked.SEEDS):
        raise ValueError("generator roster changed")
    return result


def probes(seed):
    _, repeats, scale = locked.ROLE["fit"]
    indices = np.asarray(locked.composition_cells("fit"))
    fit_cells = np.asarray(locked.MAGNITUDES)[np.repeat(indices, repeats, axis=0)]
    fit_shift = locked.rng(seed, list(locked.ROLE).index("fit") + 10).normal(
        scale=scale, size=(len(fit_cells), locked.WIDTH - 2))
    fresh_cells = np.repeat(np.asarray(FRESH_CELLS), FRESH_REPEATS, axis=0)
    if set(fresh_cells.flatten()) & set(locked.MAGNITUDES):
        raise AssertionError("diagnostic reuses a registered factor amplitude")
    fresh_shift = locked.rng(seed, FRESH_STREAM).normal(size=(len(fresh_cells), locked.WIDTH - 2))
    return {"registered_fit": (fit_cells, fit_shift)} | {
        f"fresh_shift_{value:g}": (fresh_cells, value * fresh_shift) for value in FRESH_SHIFTS}


def ratio(numerator, denominator):
    return None if denominator <= EPS else float(numerator / denominator)


def profile(inward, outward, basis, cells, nuisance, mode, root):
    coordinates = inward @ basis.T
    p = cells[:, :1] * coordinates[:, 0]
    q = cells[:, 1:] * coordinates[:, 1]
    shift = nuisance @ coordinates[:, 2:].T
    corners, unit_mixed = contrast(shift, p, q, mode)
    product = p * q
    live = np.abs(product) > EPS
    if not live.any():
        raise AssertionError("probe has no measurable factor interaction")
    normalized = np.divide(unit_mixed, product, out=np.zeros_like(product), where=live)
    point_negative = np.abs(corners) > root if mode == "silu" else np.zeros_like(corners, dtype=bool)
    finite_negative = live & (normalized < -EPS)
    finite_positive = live & (normalized > EPS)
    extent = np.abs(p) + np.abs(q)
    interval_convex = np.abs(shift) + extent <= root
    interval_concave = np.abs(shift) - extent >= root
    if mode == "silu" and (np.any(normalized[live] > 1 + 1e-10)
                           or np.any(finite_negative & interval_convex) or np.any(finite_positive & interval_concave)):
        raise AssertionError("observed SiLU contrast violated an analytic bound")
    positive_part = positive_average(shift, p, q, root, live) if mode == "silu" else live.astype(float)
    negative_part = positive_part - normalized
    if mode == "silu" and (np.min(negative_part[live]) < -1e-9 or np.max(positive_part[live]) > 1 + 1e-9):
        raise AssertionError("invalid signed curvature area")
    mean_positive = float(positive_part[live].mean())
    mean_negative = float(np.maximum(0, negative_part[live]).mean()) if mode == "silu" else 0.
    scientific_terms = unit_mixed * outward
    head = scientific_terms.sum(axis=1)
    same_weight_quadratic = (product * outward).sum(axis=1)
    individual_mass = np.abs(scientific_terms).sum()
    return {
        "negative_corner_share": float(point_negative.mean()),
        "negative_finite_unit_share": float(finite_negative.sum() / live.sum()),
        "positive_finite_unit_share": float(finite_positive.sum() / live.sum()),
        "unit_mean_normalized_contrast": float(normalized[live].mean()),
        "unit_mean_positive_local_curvature": mean_positive,
        "unit_mean_negative_local_curvature_magnitude": mean_negative,
        "negative_finite_share_of_absolute_head_contribution": ratio(
            np.abs(scientific_terms[finite_negative]).sum(), individual_mass),
        "fraction_of_unit_magnitude_retained_after_head_summation": ratio(np.abs(head).sum(), individual_mass),
        "positive_head_group_share": float((head > EPS).mean()),
        "head_contrast_rms": float(np.sqrt(np.mean(head**2))),
        "same_weight_quadratic_contrast_rms": float(np.sqrt(np.mean(same_weight_quadratic**2))),
        "head_contrast_mean": float(head.mean()),
        "maximum_absolute_corner": float(np.abs(corners).max()),
    }


def summarize(by_seed):
    mean_by_age, extrema_at_terminal = {}, {}
    for mode in ("silu", "quadratic"):
        mean_by_age[mode] = {}
        extrema_at_terminal[mode] = {}
        for age in locked.AGES:
            cell = mean_by_age[mode].setdefault(str(age), {})
            for name in by_seed[0][mode][str(age)]:
                observations = [seed[mode][str(age)][name] for seed in by_seed]
                for metric in observations[0]:
                    values = [row[metric] for row in observations if row[metric] is not None]
                    cell.setdefault(name, {})[metric] = float(np.mean(values)) if values else None
                    if age == locked.AGES[-1] and values:
                        extrema_at_terminal[mode].setdefault(name, {})[metric] = [min(values), max(values)]
    return mean_by_age, extrema_at_terminal


def run(archived, checkpoints):
    receipt = load_archived(archived)
    difference = algebra_check()
    threshold = transition()
    paired, fit_error = [], 0.
    for seed in locked.SEEDS:
        basis, _ = locked.basis_and_start(seed)
        generated = probes(seed)
        curves = {mode: {} for mode in ("silu", "quadratic")}
        for mode, curve in curves.items():
            for age in locked.AGES:
                path = checkpoints / str(seed) / "colocated" / mode / f"age-{age}.pt"
                old = receipt["by_seed"][str(seed)]["colocated"][mode][str(age)]
                if locked.digest(path) != old["weights_sha256"]:
                    raise ValueError("checkpoint bytes did not match the sealed trajectory")
                weight = torch.load(path, map_location="cpu", weights_only=True)
                if weight["age"] != age or set(weight["model"]) != {"inward", "outward"}:
                    raise ValueError("checkpoint age or representation changed")
                inward, outward = (weight["model"][name].numpy() for name in ("inward", "outward"))
                values = {name: profile(inward, outward, basis, cells, noise, mode, threshold)
                          for name, (cells, noise) in generated.items()}
                fit_difference = abs(values["registered_fit"]["head_contrast_rms"] - old["fit"]["query_mixed_contrast_rms"])
                fit_error = max(fit_error, fit_difference)
                curve[str(age)] = values
        paired.append(curves)
    if fit_error > 1e-11:
        raise AssertionError("geometry replay does not reproduce the archived fit contrast")
    average, extrema = summarize(paired)
    return {"study": STUDY, "purpose": "post-hoc curvature geometry, no scoring or checkpoint selection",
            "archived_receipt_sha256": ARCHIVE_SHA256, "archived_generator_sha256": SOURCE_SHA256,
            "diagnostic_sha256": locked.digest(Path(__file__)),
            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "dtype": "float64"},
            "checked_checkpoint_count": len(locked.SEEDS) * len(locked.AGES) * 2,
            "ages": locked.AGES, "seed_count": len(locked.SEEDS), "fresh_amplitude_cells": FRESH_CELLS,
            "fresh_repeats_per_cell_per_seed": FRESH_REPEATS, "fresh_noise_seed_stream": FRESH_STREAM,
            "fresh_shift_scales": FRESH_SHIFTS, "numeric_zero_threshold": EPS,
            "silu_curvature_inflection_abs": threshold, "integral_check_max_abs_error": difference,
            "archived_fit_contrast_max_abs_error": fit_error, "mean_across_seeds": average, "seed_ranges_at_256": extrema}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = run(args.archived, args.checkpoints)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
