"""Replay functional geometry from the sealed, generated amplitude checkpoints."""

from argparse import ArgumentParser
from pathlib import Path
from platform import python_version

import numpy as np
import torch

import run_gain as gain
from match_gain_fit_loss import PRIOR_LOCK_SHA256, load_parameters


STUDY = "kam-query-curvature-amplitude-function-geometry-v1"
PROTOCOL_SHA256 = "56a003ec13aa797092b8dedbffe4fb4bf9a7d37d8ef56cf8f749c536bf21957e"
PROTOCOL_COMMIT = "d6f9b2eb"
LANE = "colocated"
AGES = (0, 8, 32, 96, 256)
OFFSETS = (0.25, 0.65, 1.10, 1.55)
NUISANCE_SD = (0., .42, .84)
ORDERS = (32, 64)
W, H = gain.prior.WIDTH, gain.prior.HIDDEN
SURFACE_ROLES = ("raw", "normalized")
PRIMARY = ("signed_product_alignment", "mean_response_ratio_sigma_0p84_to_zero")
DRAWS, DRAW_SEED = 20_000, 912181


def cue_coordinates(inward, basis):
    return inward @ basis.T


def origin_hessian(inward, outward, multiplier):
    # Both registered even maps have second derivative one at zero before scaling.
    return multiplier * (inward.T @ (outward[:, None] * inward))


def hessian_metrics(hessian):
    norm = float(np.linalg.norm(hessian))
    cue_cue = hessian[:2, :2]
    off_factor = hessian.copy()
    off_factor[:2, :2] = 0.
    product = float((cue_cue[0, 1] + cue_cue[1, 0]) / np.sqrt(2.))
    return {
        "hessian_frobenius": norm,
        "installed_product_coefficient": float(cue_cue[0, 1]),
        "product_projection": product,
        "signed_product_alignment": product / norm if norm else None,
        "off_factor_frobenius_fraction": float(np.linalg.norm(off_factor)) / norm if norm else None,
    }


def quadrature(order):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return np.sqrt(2.) * nodes, weights / np.sqrt(np.pi)


def finite_surface(inward, outward, activation, multiplier, hermite, offsets=OFFSETS, nuisance_sd=NUISANCE_SD):
    """Return the exact four-corner formula averaged by 1-D Gaussian quadrature.

    Linearity of expectation reduces the isotropic nuisance contribution of
    each row to the scalar normal with SD sigma * ||inward_nuisance||.
    """
    if activation == "silu":
        def even(x):
            return x * np.tanh(x / 2)
    elif activation == "quadratic":
        def even(x):
            return x**2 / 2
    else:
        raise ValueError("expected a registered even map")

    gaussian, weights = hermite
    sigma = np.asarray(nuisance_sd, dtype=np.float64)[:, None, None, None, None]
    p = np.asarray(offsets, dtype=np.float64)[None, :, None, None, None]
    q = np.asarray(offsets, dtype=np.float64)[None, None, :, None, None]
    nuisance_norms = np.linalg.norm(inward[:, 2:], axis=1)
    z = sigma * nuisance_norms[None, None, None, :, None] * gaussian[None, None, None, None, :]
    dp = p * inward[None, None, None, :, None, 0]
    dq = q * inward[None, None, None, :, None, 1]
    mixed = ((even(z + dp + dq) - even(z + dp - dq)) - (even(z - dp + dq) - even(z - dp - dq))) / (4 * p * q)
    return multiplier * np.einsum("spqhn,n,h->spq", mixed, weights, outward)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def probe(inward, outward, activation, multiplier, quadratures):
    hessian = origin_hessian(inward, outward, multiplier)
    lower, surface = (finite_surface(inward, outward, activation, multiplier, quadratures[order]) for order in ORDERS)
    if not np.isfinite(hessian).all() or not np.isfinite(lower).all() or not np.isfinite(surface).all():
        raise ValueError("checkpoint yielded nonfinite geometry")
    zero_shift_mean = float(surface[0].mean())
    normalization = "positive" if zero_shift_mean > 0. else "zero" if zero_shift_mean == 0. else "negative"
    normalized = surface / zero_shift_mean if zero_shift_mean > 0. else None
    metrics = hessian_metrics(hessian) | {
        "quadrature_32_64_max_abs_difference": float(np.max(np.abs(lower - surface))),
        "quadratic_constant_max_abs_error": (
            float(np.max(np.abs(surface - hessian[0, 1]))) if activation == "quadratic" else None
        ),
        "normalization_zero_shift_mean": zero_shift_mean,
        "mean_response_ratio_sigma_0p84_to_zero": float(normalized[-1].mean()) if normalized is not None else None,
    }
    return metrics, {"raw": surface, "normalized": normalized}, normalization


def surface_metrics(surface, comparators):
    if surface is None:
        return dict.fromkeys(("mean", "rms", "centered_rms", "loo_distance", "centered_loo_distance",
                              "mean_pairwise_rms", "centered_mean_pairwise_rms"))
    mean = float(surface.mean())
    centered = surface - mean
    other_mean = np.mean(comparators, axis=0) if comparators else None
    other_center = other_mean - other_mean.mean() if other_mean is not None else None
    return {
        "mean": mean,
        "rms": rms(surface),
        "centered_rms": rms(centered),
        "loo_distance": rms(surface - other_mean) if other_mean is not None else None,
        "centered_loo_distance": rms(centered - other_center) if other_center is not None else None,
        "mean_pairwise_rms": float(np.mean([rms(surface - other) for other in comparators])) if comparators else None,
        "centered_mean_pairwise_rms": (
            float(np.mean([rms(centered - (other - other.mean())) for other in comparators])) if comparators else None
        ),
    }


def summarize_metrics(rows):
    result = {}
    for name in rows[0]:
        values = [row[name] for row in rows if row[name] is not None]
        result[name] = {"defined_seeds": len(values), "mean": float(np.mean(values)) if values else None,
                        "minimum": min(values) if values else None, "maximum": max(values) if values else None}
    return result


def summarize_cell(seeds, measurements):
    by_seed = {}
    for seed, (geometry, surfaces, _) in zip(seeds, measurements, strict=True):
        row = dict(geometry)
        for kind, surface in surfaces.items():
            others = [other[1][kind] for companion, other in zip(seeds, measurements, strict=True)
                      if companion != seed and other[1][kind] is not None]
            row.update({f"{kind}_{k}": value for k, value in surface_metrics(surface, others).items()})
        by_seed[str(seed)] = row

    surface_means = {}
    for kind in SURFACE_ROLES:
        represented = [record[1][kind] for record in measurements if record[1][kind] is not None]
        surface_means[kind] = np.mean(represented, axis=0).tolist() if represented else None
    return {
        "by_seed": by_seed,
        "scalar_summary": summarize_metrics(list(by_seed.values())),
        "surface_mean_by_nuisance_p_q": surface_means,
        "normalization_counts": {status: sum(record[2] == status for record in measurements)
                                 for status in ("positive", "zero", "negative")},
    }


def paired_differences(left, right, seeds):
    differences = {}
    for seed in map(str, seeds):
        differences[seed] = {
            name: a - b if a is not None and b is not None else None
            for name, a in left["by_seed"][seed].items()
            for b in (right["by_seed"][seed][name],)
        }
    return {"by_seed": differences, "scalar_summary": summarize_metrics(list(differences.values()))}


def final_intervals(comparisons, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    draw_indices = {}
    results = {}
    for name, ages in comparisons.items():
        differences = ages[str(AGES[-1])]["by_seed"]
        results[name] = {}
        for metric in PRIMARY:
            paired_seeds = tuple(seed for seed, row in differences.items() if row[metric] is not None)
            count = len(paired_seeds)
            row = {"paired_seeds": count, "mean": None, "percentile_95": None}
            if paired_seeds:
                if paired_seeds not in draw_indices:
                    draw_indices[paired_seeds] = rng.integers(count, size=(draws, count))
                values = np.array([differences[seed][metric] for seed in paired_seeds])
                resampled = values[draw_indices[paired_seeds]].mean(axis=1)
                row["mean"] = float(values.mean())
                row["percentile_95"] = np.quantile(resampled, (.025, .975)).tolist()
            results[name][metric] = row
    return results


def measure_archive(checkpoints, pin):
    locked = gain.open_lock(checkpoints, pin)
    quadratures = {order: quadrature(order) for order in ORDERS}
    observations = {arm: {age: [] for age in AGES} for arm in gain.ARMS}
    for seed in gain.SEEDS:
        basis, start = gain.prior.basis_and_start(seed)
        if not np.allclose(basis @ basis.T, np.eye(W), rtol=0., atol=1e-13):
            raise ValueError("the regenerated physical-to-cue basis is not orthonormal")
        for arm, (activation, multiplier) in gain.ARMS.items():
            trace = locked["by_seed"][str(seed)][LANE][arm]
            for age in AGES:
                weights = load_parameters(checkpoints, seed, LANE, arm, age, trace[str(age)])
                inward, outward = weights["inward"], weights["outward"]
                if inward.shape != (H, W) or outward.shape != (H,):
                    raise ValueError("a sealed parameter had the wrong shape")
                if not age and (not torch.equal(inward, start) or int(outward.count_nonzero()) != 0):
                    raise ValueError("a sealed zero-age checkpoint does not match the regenerated start")
                in_cues = cue_coordinates(inward.numpy(), basis)
                observations[arm][age].append(probe(in_cues, outward.numpy(), activation, multiplier, quadratures))
    return {arm: {str(age): summarize_cell(gain.SEEDS, records) for age, records in ages.items()}
            for arm, ages in observations.items()}


def run(checkpoints, protocol):
    if gain.prior.digest(protocol) != PROTOCOL_SHA256:
        raise ValueError("the registered prospective plan differs from its committed SHA-256")
    by_arm_age = measure_archive(checkpoints, PRIOR_LOCK_SHA256)
    comparisons = {
        name: {str(age): paired_differences(by_arm_age[left][str(age)], by_arm_age[right][str(age)], gain.SEEDS)
               for age in AGES}
        for name, (left, right) in gain.CONTRASTS.items()
    }
    return {
        "study": STUDY,
        "provenance": {
            "prospective_protocol_sha256": PROTOCOL_SHA256,
            "prospective_protocol_commit": PROTOCOL_COMMIT,
            "original_fit_development_lock_sha256": PRIOR_LOCK_SHA256,
            "original_gain_source_sha256": gain.prior.digest(Path(gain.__file__)),
            "original_generator_sha256": gain.prior.digest(Path(gain.prior.__file__)),
            "audit_source_sha256": gain.prior.digest(Path(__file__)),
            "runtime": {"python": python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
            "original_checkpoint_files_authenticated": len(gain.SEEDS) * len(gain.prior.LANES) * len(gain.ARMS) * len(gain.prior.AGES),
            "checkpoint_states_measured": len(gain.SEEDS) * len(gain.ARMS) * len(AGES),
            "regenerated_orthonormal_bases": len(gain.SEEDS),
            "zero_age_starts_verified": len(gain.SEEDS) * len(gain.ARMS),
            "held_panels_or_scores_read": False,
            "fitting_or_checkpoint_selection_performed": False,
        },
        "design": {
            "lane": LANE, "ages": AGES, "arms": gain.ARMS, "seeds": gain.SEEDS,
            "inward_shape": [H, W], "outward_shape": [H], "positive_cue_offsets": OFFSETS,
            "isotropic_nuisance_standard_deviations": NUISANCE_SD, "quadrature_orders": ORDERS,
            "represented_quadrature_order": ORDERS[-1], "per_fit_surface_shape_nuisance_p_q": [len(NUISANCE_SD), len(OFFSETS), len(OFFSETS)],
            "normalization": "Divide each whole finite surface by its mean at sigma=0 only when that mean is positive.",
            "mean_pairwise_rms": "For each fit, average the RMS distance to each other defined fit in its arm and age.",
            "centered_mean_pairwise_rms": "Same pairwise average after subtracting each surface's own full-grid mean.",
            "loo_distance": "RMS over the fixed grid from the mean of all other defined fits in the same arm and age.",
            "centered_loo_distance": "Same RMS after subtracting each surface's own mean across the full grid.",
            "scope": "Descriptive fixed-seed geometry of generated query-head functions. No task outcomes or native transfer measured.",
        },
        "by_arm_age": by_arm_age,
        "paired_amplitude_contrasts_by_age": comparisons,
        "final_primary_intervals": {
            "age": AGES[-1], "draws": DRAWS, "pcg64_seed": DRAW_SEED,
            "orientations_left_minus_right": gain.CONTRASTS,
            "results": final_intervals(comparisons),
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("GEOMETRY_PROSPECT.md"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    gain.write(args.output, run(args.checkpoints, args.protocol))


if __name__ == "__main__":
    main()
