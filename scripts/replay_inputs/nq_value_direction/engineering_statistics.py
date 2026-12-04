"""Read the complete shared-ray engineering score arrays and release only aggregates.

The caller owns exact provenance, physical admission, and private tape custody.
This file and the existing reader_metric_statistics module import no torch.
"""

import math

import numpy as np

from reader_metric_statistics import (
    BANKS, GEOMETRY, HEX, HOSTS, PARTS, PATHS, REMAINDERS, SEEDS, WIDTHS,
    _cell, _point, _pointwise, _resample, exact_keys, finite, require, same_float,
)


ARMS = ("natural_x", "learned_u", "projected_x", "projected_u", "random_span", "oracle_span", "oracle_full")
IN_SPAN = ("projected_x", "projected_u", "random_span", "oracle_span")
CONTROL_FLOORS = {"full": .10, "matched_high": .01}
CONTRASTS = {
    "oracle_full_minus_span": ("oracle_full", "oracle_span"),
    "oracle_span_minus_projected_u": ("oracle_span", "projected_u"),
    "projected_x_minus_projected_u": ("projected_x", "projected_u"),
    "projected_x_minus_random_span": ("projected_x", "random_span"),
}
ORACLE_CONTRASTS = tuple(CONTRASTS)[:2]
SPLIT_FIELDS = ("inside_signed_vjp", "outside_signed_vjp", "outside_bound")
DIRECTION_FIELDS = ("ideal_full_gain", "ideal_span_gain", "same_radius_span_fraction", "shared_gradient_norm",
                    "shared_projected_gradient_norm", "signed_projected_u_alignment")
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 913903
PRACTICAL, EQUIVALENCE = .01, .01


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-11)


def _bounded_magnitude(value, bound):
    return abs(value) <= bound or _close(abs(value), bound)


def _score_cell(raw):
    existing = (*PATHS, *REMAINDERS, *GEOMETRY)
    require(exact_keys(raw, (*existing, *SPLIT_FIELDS)), "shared-ray cell fields differ")
    _cell({key: raw[key] for key in existing})
    require(all(finite(raw[key]) for key in SPLIT_FIELDS), "nonfinite slope decomposition")
    inside, outside, bound = (raw[key] for key in SPLIT_FIELDS)
    require(bound >= 0. and _bounded_magnitude(outside, bound), "off-span VJP exceeds its certified bound")
    require(_close(inside + outside, raw["predicted"]["odd"]), "inside and outside VJP do not recover the full odd slope")
    return [raw[path][part] for path in PATHS for part in PARTS] + [inside, outside, bound]


def _ideal_cell(raw):
    require(exact_keys(raw, (*DIRECTION_FIELDS, "ideal_signed_by_arm"))
            and all(finite(raw[key]) for key in DIRECTION_FIELDS)
            and exact_keys(raw["ideal_signed_by_arm"], ARMS)
            and all(finite(value) for value in raw["ideal_signed_by_arm"].values()),
            "missing or degenerate ideal direction in the complete engineering roster")
    full, span, ratio, norm, projected, cosine = (raw[key] for key in DIRECTION_FIELDS)
    slopes = raw["ideal_signed_by_arm"]
    require(full > 0. and span > 0. and norm > 0. and projected > 0.
            and _bounded_magnitude(span, full) and _bounded_magnitude(cosine, 1.)
            and _close(ratio, projected / norm) and _close(ratio, span / full)
            and _close(slopes["oracle_full"], full) and _close(slopes["oracle_span"], span)
            and _close(slopes["projected_u"], cosine * span)
            and all(_bounded_magnitude(value, span if arm in IN_SPAN else full) for arm, value in slopes.items()),
            "shared gradient radius, optimum or signed alignment failed identity")
    return tuple(slopes[arm] for arm in ARMS), tuple(raw[key] for key in DIRECTION_FIELDS)


def _read(rows_by_seed):
    require(exact_keys(rows_by_seed, SEEDS) and all(type(key) is int for key in rows_by_seed),
            "expected the three fixed engineering fits")
    bank_shape = (16, len(SEEDS), len(BANKS))
    scores = np.empty((*bank_shape, len(ARMS), len(HOSTS), len(PATHS) * len(PARTS) + len(SPLIT_FIELDS)))
    ideal = np.empty((*bank_shape, len(ARMS)))
    geometry = np.empty((*bank_shape, len(DIRECTION_FIELDS)))
    controls = np.empty((*bank_shape, len(CONTROL_FLOORS), len(HOSTS)))
    rosters, reference = [], {}
    for fit, seed in enumerate(SEEDS):
        rows = rows_by_seed[seed]
        require(type(rows) is list and len(rows) == 16, "expected all 16 engineering articles in each fit")
        roster = []
        for article, row in enumerate(rows):
            require(exact_keys(row, ("id", "width", "arms", "geometry", "controls"))
                    and type(row["id"]) is str and HEX.fullmatch(row["id"])
                    and type(row["width"]) is int and 2048 <= row["width"] <= 8128
                    and exact_keys(row["arms"], ARMS) and exact_keys(row["geometry"], BANKS)
                    and exact_keys(row["controls"], CONTROL_FLOORS), "engineering row or outer score fields differ")
            roster.append((row["id"], row["width"]))
            for bank, name in enumerate(BANKS):
                ideal[article, fit, bank], geometry[article, fit, bank] = _ideal_cell(row["geometry"][name])
                for arm, arm_name in enumerate(ARMS):
                    arm_row = row["arms"][arm_name]
                    require(exact_keys(arm_row, BANKS) and exact_keys(arm_row[name], HOSTS),
                            "fixed witness/editorial bank or removed/sham host is missing")
                    for host, role in enumerate(HOSTS):
                        raw = arm_row[name][role]
                        scores[article, fit, bank, arm, host] = _score_cell(raw)
                        for path in ("native", "shadow"):
                            score = raw[path]["stock"]
                            require(same_float(reference.setdefault((article, role, path), score), score),
                                    "the frozen stock score changed across arm, bank or fixed donor fit")
                for ctrl, ctrl_name in enumerate(CONTROL_FLOORS):
                    base = row["controls"][ctrl_name]
                    require(exact_keys(base, BANKS) and exact_keys(base[name], HOSTS),
                            "positive control has incorrect bank or host fields")
                    for host, role in enumerate(HOSTS):
                        score = base[name][role]
                        require(finite(score), "positive control contains a nonfinite oriented score")
                        if ctrl_name == "full":
                            require(same_float(reference.setdefault((article, name, role, "full"), score), score),
                                    "the full untouched base score changed across donor fits")
                        controls[article, fit, bank, ctrl, host] = score
        rosters.append(roster)
    require(rosters[0] == rosters[1] == rosters[2] and len({row[0] for row in rosters[0]}) == 16,
            "engineering roster order or unique identities changed")
    bands = np.array([width > 4096 for _, width in rosters[0]])
    indices = (np.flatnonzero(~bands), np.flatnonzero(bands))
    require(tuple(map(len, indices)) == (8, 8), "engineering roster must include eight articles in each width")
    return scores, ideal, geometry, controls, indices


def _simultaneous(metrics, indices, draws):
    output, standardized = {}, []
    for name, values in metrics.items():
        estimate = output[name] = _point(values, indices)
        samples = _resample(values, indices, draws)
        sd = float(samples.std()) if np.ptp(samples) > 0. else 0.
        estimate["bootstrap_sd"] = sd
        standardized.append(np.abs((samples - estimate["mean"]) / sd) if sd else np.zeros_like(samples))
    critical = float(np.quantile(np.max(standardized, axis=0), .95, method="linear"))
    for item in output.values():
        mean, radius = item["mean"], item["bootstrap_sd"] * critical
        item["paired_simultaneous_ci95"] = [mean - radius, mean + radius]
    return output, critical


def _bank_metrics(values, indices, draws):
    witness, editorial = (values[..., bank] for bank in range(len(BANKS)))
    return {key: _pointwise(x, indices, draws) for key, x in
            (("W", witness), ("C", editorial), ("W_minus_C", witness - editorial))}


def _contrast(values, first, second):
    return values[..., ARMS.index(first)] - values[..., ARMS.index(second)]


def _residual_arrays(paths, ideal, split):
    remainders, diagnostics = {}, {}
    for name in ORACLE_CONTRASTS:
        left, right = CONTRASTS[name]
        native, shadow, represented, analytic = (
            _contrast(x[:, :, 0], left, right) for x in (*paths.values(), ideal)
        )
        if left == "oracle_full":
            # The full oracle intentionally uses unavailable dimensions. Its off-span
            # VJP is not rounding leakage, so check the issued span arm alone here.
            signed = split["outside_signed_vjp"][:, :, 0, ARMS.index(right)]
            bound = split["outside_bound"][:, :, 0, ARMS.index(right)]
        else:
            signed = _contrast(split["outside_signed_vjp"][:, :, 0], left, right)
            bound = sum(split["outside_bound"][:, :, 0, ARMS.index(arm)] for arm in (left, right))
        pieces = {"shadow_minus_vjp": shadow - represented, "native_minus_shadow": native - shadow,
                  "native_minus_vjp": native - represented, "vjp_minus_ideal": represented - analytic,
                  "projection_lattice_vjp": signed}
        require(np.allclose(native - analytic, pieces["shadow_minus_vjp"] + pieces["native_minus_shadow"]
                            + pieces["vjp_minus_ideal"], rtol=1e-12, atol=1e-12),
                "native-to-ideal odd gap does not close through gradient and shadow")
        remainders.update({f"{name}.{key}": value for key, value in pieces.items()})
        diagnostics[name] = {"native_minus_ideal": native - analytic, "lattice_absolute_upper_bound": bound}
    return remainders, diagnostics


def _decision(primary, numerical, controls, arm_lattice):
    checked = {name: {"floor": floor,
                      "passed": controls[name]["W_minus_C"]["mean"] >= floor
                      and controls[name]["W_minus_C"]["paired_pointwise_ci95"][0] > 0.}
               for name, floor in CONTROL_FLOORS.items()}
    passed = {name: point["mean"] >= PRACTICAL and point["paired_simultaneous_ci95"][0] > 0.
              and all(value > 0. for value in point["by_fit"].values()) for name, point in primary.items()}
    bounded = {name: {key.split(".", 1)[1]: -EQUIVALENCE < lim["paired_simultaneous_ci95"][0]
                     and lim["paired_simultaneous_ci95"][1] < EQUIVALENCE
                     for key, lim in numerical.items() if key.startswith(name + ".")}
               for name in ORACLE_CONTRASTS}
    controls_ok = all(item["passed"] for item in checked.values())
    arm_requirements = {"oracle_full_minus_span": ("oracle_span",),
                        "oracle_span_minus_projected_u": ("oracle_span", "projected_u")}
    return {"native_positive_checks_before_controls": passed, "positive_controls": checked,
            "native_assay_calibrated": controls_ok, "numerical_remainders_within_interval": bounded,
            "arm_lattice_below_equivalence": arm_lattice,
            "engineering_oracle_contrast_supported": {
                name: controls_ok and passed[name] and all(bounded[name].values())
                and all(arm_lattice[arm] for arm in arm_requirements[name]) for name in ORACLE_CONTRASTS},
            "held_confirmation_authorized": False, "intervention_fork_authorized": False}


def reduce_engineering(rows_by_seed):
    """Grade the complete primary engineering dose. No IDs or row values are released."""
    scores, ideal, geometry, raw_controls, indices = _read(rows_by_seed)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = tuple(rng.integers(0, len(rows), size=(BOOTSTRAP_DRAWS, len(rows))) for rows in indices)
    mean_host = scores.mean(axis=-2)
    paths = {name: mean_host[..., j * len(PARTS)] for j, name in enumerate(PATHS)}
    split = {name: mean_host[..., len(PATHS) * len(PARTS) + j] for j, name in enumerate(SPLIT_FIELDS)}
    primary, critical = _simultaneous({name: _contrast(paths["native"][:, :, 0], *pair)
                                       for name, pair in CONTRASTS.items()}, indices, draws)
    remainder, residual_details = _residual_arrays(paths, ideal, split)
    # Averaging absolute hostwise leakage prevents cancellation between R and S,
    # and choosing it before the article bootstrap prevents cancellation across fits.
    individual_lattice = {}
    for arm in IN_SPAN:
        at = ARMS.index(arm)
        odd_outside = scores[:, :, 0, at, :, len(PATHS) * len(PARTS) + 1]
        remainder[f"{arm}.absolute_W_lattice_vjp"] = np.abs(odd_outside).mean(axis=-1)
        individual_lattice[arm] = {name: _pointwise(values[:, :, 0, at], indices, draws)
                                   for name, values in split.items() if name != "inside_signed_vjp"}
    numeric, numeric_critical = _simultaneous(remainder, indices, draws)
    arm_lattice = {arm: numeric[f"{arm}.absolute_W_lattice_vjp"]["paired_simultaneous_ci95"][1] < EQUIVALENCE
                   for arm in IN_SPAN}
    controls = {name: _bank_metrics((raw_controls[..., j, 0] - raw_controls[..., j, 1]) / 2., indices, draws)
                for j, name in enumerate(CONTROL_FLOORS)}
    path_arms = {path: {name: _bank_metrics(data[..., j], indices, draws) for j, name in enumerate(ARMS)}
                 for path, data in {**paths, "ideal": ideal}.items()}
    secondary = {name: {path: _bank_metrics(_contrast(data, *pair), indices, draws)
                        for path, data in {**paths, "ideal": ideal}.items()}
                 for name, pair in CONTRASTS.items()}
    return {"study": "kam-nq-frozen-suffix-shared-ray-engineering-v1", "development_only": True,
            "primary_dose": "original_low", "held_role_opened": False, "individual_scores_exported": False,
            "units": "nats per supplied answer token unless stated otherwise", "fixed_fit_seeds": list(SEEDS),
            "articles_by_width": dict(zip(WIDTHS, map(len, indices), strict=True)),
            "primary_native_W": primary, "paired_pointwise_contrasts": secondary,
            "arm_odd_responses": path_arms,
            "native_even_response_by_arm": {
                arm: _bank_metrics(mean_host[..., at, 1], indices, draws) for at, arm in enumerate(ARMS)},
            "positive_controls": controls,
            "oracle_W_readout_checks": {
                "full_native_positive_pointwise": path_arms["native"]["oracle_full"]["W"]["paired_pointwise_ci95"][0] > 0.,
                "span_native_positive_pointwise": path_arms["native"]["oracle_span"]["W"]["paired_pointwise_ci95"][0] > 0.,
                "full_native_odd": path_arms["native"]["oracle_full"]["W"],
                "span_native_odd": path_arms["native"]["oracle_span"]["W"],
                "ideal_span_over_full": _pointwise(geometry[:, :, 0, DIRECTION_FIELDS.index("same_radius_span_fraction")],
                                                   indices, draws)},
            "shared_ray_geometry": {field: {name: _point(geometry[:, :, bank, j], indices)
                                            for bank, name in enumerate(BANKS)}
                                    for j, field in enumerate(DIRECTION_FIELDS)},
            "numerical_W_checks": numeric, "projected_W_lattice_by_arm": individual_lattice,
            "numerical_W_descriptive_pointwise": {name: {field: _pointwise(values, indices, draws)
                                                         for field, values in item.items()}
                                                   for name, item in residual_details.items()},
            "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "generator": "PCG64",
                          "unit": "whole_article_inside_width_fixed_fits_averaged_within_article",
                          "primary_W_critical": critical, "numerical_W_critical": numeric_critical},
            "decision": _decision(primary, numeric, controls, arm_lattice)}
