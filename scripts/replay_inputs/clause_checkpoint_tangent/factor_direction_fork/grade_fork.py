"""Grade the independently sealed factor fork on a fresh generated role."""

from itertools import product
import io
import json

import numpy as np
import torch


COUNTS = (8, 12, 16)
PATTERNS = (np.arange(16, dtype=np.int64)[:, None] >> np.arange(4, dtype=np.int64)[None, :]) & 1
TWICE_CONTRAST = np.stack((PATTERNS[:, 3] - PATTERNS[:, 1] + PATTERNS[:, 2] - PATTERNS[:, 0],
                           2 * (PATTERNS[:, 2] - PATTERNS[:, 1])), axis=-1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fit_model(f, root, seed, arm, age, pins, tools):
    exact, p, reference, _, _ = tools
    name = f.model_name(seed, arm, age)
    weights = torch.load(io.BytesIO(f.signed(root / name, pins[name])), weights_only=True, map_location="cpu")
    model = p.new_model(reference, "full", seed)
    model.load_state_dict(weights, strict=True)
    exact.match_state(model.state_dict(), weights)
    return model


def fp64_maps(model, exact, teacher):
    params = {key: x.detach().double() for key, x in model.named_parameters()}
    matrix = exact.matrix(params)
    alternate = exact.independent_matrix(params)
    error = exact.audit_close(matrix, alternate, (float(matrix.norm()),),
                              "independent effective covariance matrix does not close")
    size = float(matrix.norm())
    return matrix, {"effective_frobenius": size, "teacher_cosine": exact.cosine(matrix, teacher),
                    "independent_matrix_max_abs_error": error}


def design(layout, valid):
    d = layout.shape[-1] // 2
    x = layout[:, 0, :, :d].double().masked_fill(~valid[:, :, None], 0.)
    x_second = layout[:, 1, :, :d].double().masked_fill(~valid[:, :, None], 0.)
    y_first = layout[:, 0, :, d:].double().masked_fill(~valid[:, :, None], 0.)
    y_second = layout[:, 1, :, d:].double().masked_fill(~valid[:, :, None], 0.)
    require(torch.equal(x, x_second) and bool((valid.sum(-1) > 0).all())
            and torch.allclose(y_first.sum(1), y_second.sum(1), rtol=0., atol=5e-14),
            "paired untouched clause marginals differ")
    return x.transpose(1, 2) @ (y_first - y_second) / valid.sum(-1).double().sqrt()[:, None, None]


def native_margins(reference, model, panel):
    chunks = []
    for start in range(0, len(panel.target), 128):
        batch = panel.take(slice(start, start + 128))
        chunks.append(torch.stack((reference.margins(model, batch, batch.values),
                                   reference.margins(model, batch, batch.relabeled_values())), dim=1))
    result = torch.cat(chunks)
    require(result.dtype == torch.float32 and result.shape == (len(panel.target), 2)
            and bool(torch.isfinite(result).all()), "native paired margins are not finite aligned FP32")
    return result.double()


@torch.no_grad()
def read_model(model, panel, designs, exact, reference, teacher, full_norm):
    matrix, geometry = fp64_maps(model, exact, teacher)
    stock = panel.stock.double()[:, None]
    sign = panel.target.double()[:, None]
    branch = (designs * matrix).sum(dim=(-2, -1))
    reduced = sign * (stock + branch)
    native = native_margins(reference, model, panel)
    error = (native - reduced).abs()
    require(bool((error <= .0001 + .000002 * torch.maximum(native.abs(), reduced.abs())).all()),
            "native and effective matrix signed margins differ beyond the registered allowance")
    strict = (native > 0.).all(dim=1)
    alternate = (reduced > 0.).all(dim=1)
    current = geometry["effective_frobenius"]
    scaled = sign * (stock + branch * (full_norm / current)) if current else None
    counts = {str(length): int(strict[panel.length == length].sum()) for length in COUNTS}
    return strict.numpy(), {
        **geometry,
        "native_strict_by_length": counts,
        "native_layout_ties": int((native == 0.).sum()),
        "native_fp64_layout_sign_disagreement": int(((native > 0.) != (reduced > 0.)).sum()),
        "native_fp64_strict_sign_disagreement": int((strict != alternate).sum()),
        "native_fp64_max_margin_error": float(error.max()),
        "signed_branch_margin_mean": float((sign * branch).mean()),
        "native_signed_layout_margin_absolute_difference_mean": float((native[:, 0] - native[:, 1]).abs().mean()),
        "stock_free_strict": int(((sign * branch) > 0.).all(dim=1).sum()),
        "full_matrix_norm_matched_strict": int((scaled > 0.).all(dim=1).sum()) if scaled is not None else None,
    }


def verified_scope(args, tools, f):
    seal = json.loads(f.signed(args.seal, args.seal_sha))
    require({key: seal[key] for key in f.header()} == f.header()
            and seal["fit_lock_sha256"] == args.fit_sha and seal["scorer_sha256"] == args.scorer_sha
            and seal["joint_independent_archives_exact"] is True
            and seal["raw_held_outcomes_opened"] is False and seal["all_branch_checkpoint_bytes_verified"] == 108
            and seal["original_control_archived_file_checks_per_fit"] == 3,
            "the original-controls and fit seal differ")
    return f.read_fit(args.fit_root, args.fit_sha, tools[0])


def admit_panel(reference, panel):
    total = len(COUNTS) * reference.HELD_PER_LENGTH
    require(len(panel.target) == total and bool(((panel.target == 1.) | (panel.target == -1.)).all())
            and set(panel.length.tolist()) == set(COUNTS), "the fresh generated role is unbalanced or malformed")
    gaps = panel.gap_bin.numpy()
    require(gaps.shape == (total,) and set(gaps.tolist()) == {0, 1, 2}, "fresh panel lost a gap stratum")
    for length in COUNTS:
        rows = panel.length.numpy() == length
        require(int(rows.sum()) == reference.HELD_PER_LENGTH and set(gaps[rows].tolist()) == {0, 1, 2},
                "fresh panel lost a fixed length/gap group")
    return gaps


def paired_bootstrap(score_by_seed, strata_by_seed, draws, rng):
    """Draw exact multinomial sufficient counts for paired whole-family resamples."""
    paired_counts, totals, fit_effects = [], [], []
    sample = np.zeros((draws, 2), dtype=np.int64)
    for scores, (lengths, gaps) in zip(score_by_seed, strata_by_seed, strict=True):
        require(scores.ndim == 2 and scores.shape[1:] == (4,) and scores.dtype == np.bool_
                and lengths.shape == gaps.shape == (len(scores),), "paired family score shape changed")
        codes = scores @ (1 << np.arange(4, dtype=np.int64))
        per_fit = TWICE_CONTRAST[codes].sum(axis=0)
        totals.append(per_fit)
        paired_counts.append(len(codes))
        fit_effects.append(per_fit / (2 * len(codes)))
        for length, gap in product(COUNTS, range(3)):
            group = codes[(lengths == length) & (gaps == gap)]
            require(len(group) > 0, "a frozen bootstrap stratum is empty")
            histogram = np.bincount(group, minlength=16)
            nonempty = histogram > 0
            drawn = rng.multinomial(len(group), histogram[nonempty] / len(group), size=draws)
            sample += drawn @ TWICE_CONTRAST[nonempty]
    denominator = 2 * sum(paired_counts)
    estimate = np.sum(totals, axis=0) / denominator
    radius = float(np.quantile(np.abs(sample / denominator - estimate).max(axis=1), .95, method="higher"))
    return np.array(fit_effects), estimate, radius


def arm_means(panels, arms, seeds):
    per_age = {}
    for age, paired in panels.items():
        if age == "128":
            arm_labels = ("common",)
        else:
            arm_labels = arms
        data = np.stack(paired)
        require(data.shape[0] == len(seeds) and data.shape[-1] == len(arm_labels), "pair roster incomplete")
        pooled = data.mean(axis=(0, 1))
        per_age[age] = {
            name: {"strict": float(pooled[j]), "numerator": int(data[:, :, j].sum()),
                   "by_fixed_fit": dict(zip(map(str, seeds), data[:, :, j].mean(axis=1).tolist(), strict=True))}
            for j, name in enumerate(arm_labels)
        }
    return per_age


def contrast_summaries(panels):
    summaries = {}
    for age, acquisitions in panels.items():
        if age == "128":
            continue
        means = np.stack(acquisitions).mean(axis=1)
        neither, norm, direction, full = means.T
        rows = {"direction_effect": ((full - norm) + (direction - neither)) / 2.,
                "norm_effect": ((full - direction) + (norm - neither)) / 2.,
                "direction_minus_norm": direction - norm,
                "interaction": full - norm - direction + neither,
                "direction_with_norm_free": full - norm, "direction_with_norm_held": direction - neither,
                "norm_with_direction_free": full - direction, "norm_with_direction_held": norm - neither}
        summaries[age] = {name: float(value.mean()) for name, value in rows.items()}
    return summaries


def held(args, tools, f):
    lock = verified_scope(args, tools, f)
    exact, _, reference, _, latent = tools
    a, b = (vec.double() / vec.double().norm() for vec in latent)
    teacher = a[:, None] * b[None, :]
    arms, seeds = f.ARMS, f.SEEDS
    panels = {str(age): [] for age in f.AGES}
    strata, fit_results = [], {}
    for seed in seeds:
        panel = reference.make_panel(seed, f.ROLE, reference.SHIFTED_LENGTHS, reference.HELD_PER_LENGTH,
                                     latent, train=False)
        gaps = admit_panel(reference, panel)
        primary_strata = (panel.length.numpy(), gaps)
        designs = torch.stack((design(panel.values, panel.valid), design(panel.relabeled_values(), panel.valid)), dim=1)
        design_error = float((designs[:, 0] - designs[:, 1]).abs().max())
        require(design_error <= 5e-14, "the same generated pairing changed under joint physical relabeling")
        pins = lock["fits"][str(seed)]["checkpoint_sha256"]
        per_fit = {}
        for age in f.AGES:
            label = str(age)
            roster = ("common",) if age == 128 else arms
            models = {arm: fit_model(f, args.fit_root, seed, arm, age, pins, tools) for arm in roster}
            _, full_geometry = fp64_maps(models[roster[-1]], exact, teacher)
            rows = {arm: read_model(models[arm], panel, designs, exact, reference, teacher,
                                    full_geometry["effective_frobenius"]) for arm in roster}
            panels[label].append(np.stack([rows[arm][0] for arm in roster], axis=-1))
            per_fit[label] = {arm: rows[arm][1] for arm in roster}
        strata.append(primary_strata)
        fit_results[str(seed)] = {"held_panel_sha256": panel.digest(),
                                  "independent_layout_design_max_abs_error": design_error, "checkpoints": per_fit}
    by_fit, estimate, bound = paired_bootstrap(panels["512"], strata, f.DRAW_COUNT,
                                              np.random.Generator(np.random.PCG64(f.DRAW_SEED)))
    arm_report = arm_means(panels, arms, seeds)
    contrasts = contrast_summaries(panels)
    primary = {}
    for i, (label, hurdle) in enumerate((("direction_effect", .03), ("direction_minus_norm", .02))):
        center = float(estimate[i])
        paired = by_fit[:, i].tolist()
        lo, hi = center - bound, center + bound
        require(abs(center - contrasts["512"][label]) <= 1e-14, "simultaneous bootstrap primary does not reaggregate")
        primary[label] = {"estimate": center, "simultaneous_95_interval": [lo, hi],
                          "by_fixed_fit": dict(zip(map(str, seeds), paired, strict=True)),
                          "positive_fixed_fits": sum(v > 0 for v in paired), "practical_minimum": hurdle,
                          "screen_positive": center >= hurdle and lo > 0. and sum(v > 0 for v in paired) >= 10}
    geometry = {str(seed): lock["fits"][str(seed)]["geometry"] for seed in seeds}
    return f.write_once(args.out, {
        **f.header(), "fit_lock_sha256": args.fit_sha, "pre_held_seal_sha256": args.seal_sha,
        "score_implementation_sha256": args.scorer_sha, "fresh_generated_family_count": sum(map(len, panels["512"])),
        "unit": "strict accuracy on both jointly relabeled layouts", "primary_exposure": 512,
        "recovery_exposure_descriptive": 2048, "raw_family_results_exported": False,
        "original_held_role_opened": False, "bootstrap": {"resamples": f.DRAW_COUNT, "seed": f.DRAW_SEED,
            "generator": "PCG64", "strata": "whole family within fixed seed x length x gap",
            "sampling": "joint 4-arm outcome multinomial counts per stratum, exact paired resampling law",
            "max_centered_95_radius": bound},
        "registered_primary": primary, "direction_policy_screen_passed": all(x["screen_positive"] for x in primary.values()),
        "accuracy": arm_report, "descriptive_contrasts": contrasts, "fixed_fit_diagnostics": fit_results,
        "fixed_fit_issued_projection_geometry": geometry,
    })
