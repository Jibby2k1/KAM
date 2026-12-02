"""Role construction and aggregate readout arithmetic for frozen E337 replay."""

from hashlib import sha256
from itertools import product

import numpy as np
import torch


CUES = tuple(product((0, 1), repeat=4))
MASKS = (3, 12)
SURFACES = ("pre_head_32", "raw_4", "normalized_4")
MEAN = "mean"
LINEAR = "joint_affine"
SIGN_CUBE = 2 * np.asarray(CUES) - 1
WALSH = np.asarray([[np.prod([s[i] for i in range(4) if mask & (1 << i)])
                     for s in SIGN_CUBE] for mask in range(16)], dtype=np.float64)


def require(test, error):
    if not test:
        raise ValueError(error)


def digest_records(rows):
    return sha256(np.asarray(rows, dtype="<i8").tobytes(order="C")).hexdigest()


def family(direction):
    return direction if next(v for v in direction if v) > 0 else tuple(-v for v in direction)


def ranked(domain, ray):
    return sha256((domain + "/" + ",".join(map(str, ray))).encode("ascii")).digest(), ray


def development_panel(source, cfg, space, lock):
    levels = space["development"].tolist()
    primitive = {source.primitive(row) for row in levels}
    primitive.discard((0, 0, 0, 0))
    old = [source.primitive(row) for row in levels[:cfg["support_census"]["first_scalar_tuples"]]]
    excluded = {family(row) for row in old if any(row)}
    choices = {}
    for ray in primitive:
        ordinal = int.from_bytes(ranked(cfg["direction_domain"], ray)[0][:8], "big") % 100
        require(60 <= ordinal < 80, "forbidden_direction_role")
        group = family(ray)
        if group not in excluded:
            choices.setdefault(group, []).append(ray)
    groups = sorted(choices, key=lambda row: ranked(lock["group_domain"], row))
    nc, ns = lock["calibration_groups"], lock["assessment_groups"]
    require(len({family(r) for r in primitive}) == 1071 and len(groups) >= nc + ns,
            "unexpected_antipodal_source_capacity")
    first, second = groups[:nc], groups[nc:nc+ns]
    require(len(set(first) | set(second)) == nc+ns and not set(first+second) & excluded,
            "non_disjoint_direction_groups")

    def role(selected):
        rays = [min(choices[group], key=lambda row: ranked(lock["orientation_domain"], row))
                for group in selected]
        rows = [(*cue, *(n+6 for n in ray), 11) for ray in rays for cue in CUES]
        require(len(set(rows)) == len(rows), "duplicate_balanced_cue_rows")
        return torch.tensor(rows, dtype=torch.long).reshape(len(selected), 16, 9), rays

    calibration, cal_rays = role(first)
    assessment, as_rays = role(second)
    require(float(torch.min(calibration)) >= 0 and float(torch.min(assessment)) >= 0
            and float(torch.max(calibration)) <= 11 and float(torch.max(assessment)) <= 11,
            "source_token_outside_alphabet")
    return (calibration, assessment), {
        "development_role_only": True, "eligible_antipodal_groups_before_exclusions": len(groups)+len(excluded),
        "eligible_group_count": len(groups), "excluded_groups_from_E320_balanced_fixture": len(excluded),
        "calibration_groups": nc, "assessment_groups": ns, "complete_cue_views_per_group": 16,
        "source_roles_disjoint": True,
        "calibration_direction_sha256": digest_records(cal_rays), "assessment_direction_sha256": digest_records(as_rays),
        "calibration_carrier_sha256": digest_records(calibration), "assessment_carrier_sha256": digest_records(assessment),
    }


@torch.inference_mode()
def collect(model, module, reader, carrier, device, lock, *, verify_replay=False):
    """Observe the registered head input, output and unchanged normalized stream."""
    require(carrier.ndim == 3 and tuple(carrier.shape[1:]) == (16, 9), "malformed_cube")
    flat = carrier.reshape(-1, 9)
    count = flat.shape[0]
    width = lock["batch_episodes"] * lock["episode_length"]
    result = {name: [] for name in SURFACES}
    emission = []

    def observe(_head, args, output):
        require(len(args) == 1 and tuple(args[0].shape) == (width, 9, 32) and
                tuple(output.shape) == (width, 9, 4), "unexpected_observed_head_shape")
        emission.append((args[0][:, -1].detach(), output[:, -1].detach()))

    handle = model.encoder.lm_head.register_forward_hook(observe)
    try:
        for start in range(0, count, width):
            block = flat[start:start+width]
            keep = len(block)
            block = torch.cat((block, block[:1].repeat(width-keep, 1))) if keep < width else block
            block = block.to(device).reshape(lock["batch_episodes"], lock["episode_length"], 9)
            actual = reader.hidden(model, block, module)
            require(len(emission) == 1, "one_observation_per_forward_required")
            pre, raw = emission.pop()
            nongray = (block[..., 4:8] != 6).any(dim=-1, keepdim=True)
            rebuilt = module.normalize(raw.reshape_as(actual)) * nongray
            require(reader.same_bits(actual, rebuilt), "original_normalization_reconstruction_mismatch")
            for name, tensor in zip(SURFACES, (pre, raw, actual.reshape(width, 4)), strict=True):
                require(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()),
                        "invalid_feature_surface")
                result[name].append(tensor[:keep].cpu().numpy().copy())
    finally:
        handle.remove()
    arrays = {name: np.concatenate(chunks).reshape(carrier.shape[0], 16, -1)
              for name, chunks in result.items()}
    if verify_replay:
        last = flat[:width]
        last = torch.cat((last, last[:1].repeat(width-len(last), 1))) if len(last) < width else last
        unobserved = reader.hidden(model, last.to(device).reshape(
            lock["batch_episodes"], lock["episode_length"], 9), module).cpu().numpy().reshape(width, 4)
        n = min(width, count)
        require(np.array_equal(unobserved[:n].view(np.uint8),
                               arrays["normalized_4"].reshape(-1, 4)[:n].view(np.uint8)),
                "instrumentation_changed_native_bits")
    return arrays


def joined_surfaces(features, source, module, carrier):
    with torch.no_grad():
        truth, crossed, scalars = source.values(module, carrier)
    converted = {k: np.asarray(v, dtype=np.float64) for k, v in features.items()}
    converted["oracle_teacher_features"] = truth.numpy().astype(np.float64)
    converted["raw_unmodulated_scalars"] = scalars.numpy().astype(np.float64)
    converted["crossed_cue_features"] = crossed.numpy().astype(np.float64)
    return converted, truth.numpy().astype(np.float64), scalars.numpy().astype(np.float64)


def centered_cov(x, y):
    return (x - x.mean(0)).T @ (y - y.mean(0)) / len(x)


def whiten(x):
    cov = centered_cov(x, x)
    values, basis = np.linalg.eigh(cov)
    cutoff = max(1e-10, 1e-6 * float(np.trace(cov)) / len(cov))
    scaled = basis / np.sqrt(np.maximum(values, cutoff))
    return scaled @ basis.T, values, cutoff


def error_terms(x, y):
    mux, muy = x.mean(0), y.mean(0)
    x0, y0 = x - mux, y - muy
    vx, vy = np.square(x0).mean(0), np.square(y0).mean(0)
    cross = (x0*y0).mean(0)
    sx, sy = np.sqrt(vx), np.sqrt(vy)
    offset = np.square(mux-muy)
    scale = np.square(sx-sy)
    alignment = 2*(sx*sy-cross)
    empirical_mse = np.square(x-y).mean(0)
    require(np.allclose(empirical_mse, offset+scale+alignment, rtol=1e-10, atol=1e-10),
            "coordinate_error_decomposition_failed")
    energy = np.square(y).mean(0)
    require(np.all(energy > 0), "empty_coordinate_teacher_energy")
    rows = {"raw_error": empirical_mse, "offset": offset, "standard_deviation_difference": scale,
            "signed_covariance_deficit": alignment, "teacher_energy": energy,
            "learner_mean": mux, "teacher_mean": muy, "learner_std": sx, "teacher_std": sy,
            "signed_covariance": cross}
    return {k: v.tolist() for k, v in rows.items()}


def fit_probes(x, y, mode):
    xm, ym = x.mean(0), y.mean(0)
    covariance = centered_cov(x, x)
    cross = centered_cov(x, y)
    dims = x.shape[1]
    proportional = 1e-4 * float(np.trace(covariance)) / dims
    penalty = max(1e-10, proportional)
    fit = {MEAN: (np.zeros_like(cross), ym),
           LINEAR: (np.linalg.solve(covariance + penalty*np.eye(dims), cross), ym)}
    if dims == 4 and mode != "global_rms_raw_4":
        variances = np.diag(covariance)
        a = np.divide(np.diag(cross), variances, out=np.zeros(4), where=variances > 0)
        fit.update({"raw_identity": (np.eye(4), xm),
                    "bias_only": (np.eye(4), ym),
                    "positive_diagonal": (np.diag(np.maximum(a, 0)), ym),
                    "signed_diagonal": (np.diag(a), ym)})
    return xm, fit, proportional > 1e-10


def covariance_stats(cal_x, ev_x, cal_y, ev_y, ev_cube, ev_modulation):
    transform, cov_eigs, cutoff = whiten(cal_x)
    parts = []
    means = np.einsum("ms,gsd->gmd", WALSH, ev_cube) / 16
    power_by_mask = np.square(means).sum(-1).mean(0)
    total_power = float(np.square(ev_x).sum(-1).mean())
    require(np.isclose(power_by_mask.sum(), total_power, rtol=1e-10, atol=1e-10), "walsh_parseval_failed")
    for block, mask in enumerate(MASKS):
        sl = slice(2*block, 2*block+2)
        ymat, y_eigs, y_floor = whiten(cal_y[:, sl])
        cross = centered_cov(ev_x, ev_y[:, sl])
        direct = means[:, mask].T @ ev_modulation[:, 0, sl] / len(means)
        require(np.allclose(cross, direct, rtol=1e-9, atol=1e-10), "walsh_teacher_covariance_identity_failed")
        normalized = (transform @ cross) @ ymat
        record = {"mask": mask, "signed_covariance_frobenius": float(np.linalg.norm(cross)),
                  "signed_entry_min": float(cross.min()), "signed_entry_max": float(cross.max()),
                  "raw_singular_values": np.linalg.svd(cross, compute_uv=False).tolist(),
                  "calibration_whitened_singular_values": np.linalg.svd(normalized, compute_uv=False).tolist(),
                  "teacher_calibration_eigenvalues": y_eigs.tolist(), "teacher_eigen_floor": y_floor,
                  "teacher_calibration_effective_rank": int(np.count_nonzero(y_eigs > y_floor)),
                  "teacher_block_energy": float(np.square(ev_y[:, sl]).sum(-1).mean()),
                  "learner_walsh_block_energy": float(power_by_mask[mask])}
        if ev_x.shape[1] == 4:
            other = slice(2*(1-block), 2*(1-block)+2)
            record.update({"matching_coordinate_frobenius": float(np.linalg.norm(cross[sl])),
                           "other_coordinate_frobenius": float(np.linalg.norm(cross[other])),
                           "signed_4d_by_2d": cross.tolist()})
        parts.append(record)
    norms = np.linalg.norm(ev_x, axis=1)
    return {"mask_energy_0_through_15": power_by_mask.tolist(), "total_feature_energy": total_power,
            "calibration_cov_eigenvalues": cov_eigs.tolist(),
            "calibration_eigen_floor": cutoff,
            "calibration_effective_rank": int(np.count_nonzero(cov_eigs > cutoff)),
            "assessment_feature_norm_mean": float(norms.mean()), "assessment_feature_norm_std": float(norms.std()),
            "by_teacher_factor": parts}


def block_sse(p, targets):
    return np.square(p.reshape(targets.shape)-targets).reshape(len(targets), 16, 2, 2).sum(-1).mean(1)


def cases_summary(cal, ev):
    xc, y_cal, _ = cal
    xv, y_ev, mod = ev
    y0, y1 = y_cal.reshape(-1, 4), y_ev.reshape(-1, 4)
    base_errors = block_sse(np.zeros_like(y1), y_ev)
    require(np.all(base_errors.mean(0) > 0), "missing_assessment_factor")
    rms = float(np.sqrt(np.square(xc["raw_4"]).mean()))
    rms_defined = rms > 0
    divisor = rms if rms_defined else 1.0
    xc, xv = ({**p, "global_rms_raw_4": p["raw_4"] / divisor} for p in (xc, xv))
    aggregates, losses = {}, {}
    predictions = {}
    ridge_scales = {}
    for name in xc:
        a, b = xc[name].reshape(len(y0), -1), xv[name].reshape(len(y1), -1)
        mu, fits, is_nominal_scale = fit_probes(a, y0, name)
        predicted = {k: (b-mu) @ w + bias for k, (w, bias) in fits.items()}
        if "raw_identity" in predicted:
            predicted["raw_identity"] = b
        errors = {k: block_sse(z, y_ev) for k, z in predicted.items()}
        report = {"r2_by_block": {k: (1-v.mean(0)/base_errors.mean(0)).tolist() for k, v in errors.items()},
                  "joint_r2": {k: float(1-v.sum()/base_errors.sum()) for k, v in errors.items()}}
        if name != "global_rms_raw_4":
            report.update(covariance_stats(a, b, y0, y1, xv[name], mod))
        if name in ("normalized_4", "raw_4"):
            report["raw_coordinate_error_decomposition"] = error_terms(b, y1)
        aggregates[name], losses[name] = report, errors
        ridge_scales[name] = is_nominal_scale
        if name in ("raw_4", "global_rms_raw_4"):
            predictions[name] = predicted[LINEAR]
    oracle = aggregates["oracle_teacher_features"]["joint_r2"]["raw_identity"]
    require(oracle == 1.0, "oracle_lost_exact_coordinate")
    max_delta = float(np.abs(predictions["raw_4"] - predictions["global_rms_raw_4"]).max())
    equality_relevant = rms_defined and ridge_scales["raw_4"] and ridge_scales["global_rms_raw_4"]
    require(not equality_relevant or max_delta <= 2e-6, "global_rms_control_failed")
    return {"surfaces": aggregates, "global_rescale_control": {
        "defined": rms_defined, "absolute_ridge_floor_inactive_in_both": equality_relevant, "max_prediction_delta": max_delta,
    }}, losses, base_errors


def bootstrap_errors(numer, denom, frequencies, seeds):
    denom_draw = frequencies @ denom
    require(np.all(denom_draw > 0), "bootstrap_zero_teacher_factor_energy")
    sampled = (frequencies @ numer.T) / denom_draw[:, None]
    fixed = sampled.mean(1)
    crossed = np.take_along_axis(sampled, seeds, axis=1).mean(1)
    point = numer.sum(1) / denom.sum()
    return {"paired_mean": float(point.mean()), "each_seed": point.tolist(),
            "fixed_seed_interval_95": np.quantile(fixed, (.025, .975)).tolist(),
            "crossed_seed_sensitivity_interval_95": np.quantile(crossed, (.025, .975)).tolist(),
            "strict_positive_seed_count": int(np.count_nonzero(point > 0))}


def infer(rows, denom, lock):
    counts = len(denom)
    r = np.random.Generator(np.random.PCG64(lock["direction_bootstrap_seed"]))
    s = np.random.Generator(np.random.PCG64(lock["seed_bootstrap_seed"]))
    ndraw = lock["draws"]
    ns = len(rows)
    samples = r.integers(counts, size=(ndraw, counts))
    frequencies = np.stack([np.bincount(draw, minlength=counts) for draw in samples]).astype(np.float64)
    seeds = s.integers(ns, size=(ndraw, ns))
    # Each sign is oriented so a positive change improves the first named method.
    comparisons = {
        "positive_diagonal_over_identity": ("normalized_4", "positive_diagonal", "normalized_4", "raw_identity"),
        "signed_over_positive_diagonal": ("normalized_4", "signed_diagonal", "normalized_4", "positive_diagonal"),
        "affine_over_signed_diagonal": ("normalized_4", LINEAR, "normalized_4", "signed_diagonal"),
        "raw_affine_over_normalized_affine": ("raw_4", LINEAR, "normalized_4", LINEAR),
    }
    result = {}
    for b in range(2):
        baseline = denom[:, b]
        small = {}
        for key, (aug, k, ref, j) in comparisons.items():
            v = np.stack([x[ref][j][:, b] - x[aug][k][:, b] for x in rows])
            rec = bootstrap_errors(v, baseline, frequencies, seeds)
            rec["practically_substantial"] = (
                rec["paired_mean"] >= lock["min_substantial_r2"] and rec["fixed_seed_interval_95"][0] > 0
                and rec["strict_positive_seed_count"] >= lock["min_favorable_seeds"]
            )
            small[key] = rec
        for name in SURFACES:
            numer = np.stack([baseline - x[name][LINEAR][:, b] for x in rows])
            absolute = bootstrap_errors(numer, baseline, frequencies, seeds)
            absolute["passes_informative_point_r2"] = absolute["paired_mean"] >= 0.25
            small["absolute_affine_r2_" + name] = absolute
        result[str(b)] = small
    return result
