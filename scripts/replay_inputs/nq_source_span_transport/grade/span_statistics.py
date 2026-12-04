"""Whole-article paired inference for the frozen Natural Questions source-span experiment."""

import numpy as np


FITS = (731201, 731211, 731221)
CUTS = ("embedding", "post_block16")
HOSTS = ("removed", "sham")
GROUPS = ("W", "C", "union")
METRICS = ("mean", "first", "summed")
PRIMARY = ("W", "W_minus_C", "union")
DRAWS, SEED = 20_000, 901257
STOCK_TARGET, TRANSPORT_TARGET, EQUIVALENCE = .10, .10, .05


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate(stock, edit):
    y, z = np.asarray(stock, dtype=np.float64), np.asarray(edit, dtype=np.float64)
    require(y.ndim == 3 and y.shape[1:] == (len(FITS), len(HOSTS)) and len(y) > 0
            and z.shape == (len(y), len(FITS), len(CUTS), len(HOSTS), len(GROUPS))
            and all(np.isfinite(value).all() and (value <= 0.).all() for value in (y, z)),
            "expected complete finite nonpositive likelihoods by article, fit, cut, host and source group")
    return y, z


def raw_contrasts(stock, edit):
    y, z = validate(stock, edit)
    response = y[:, :, 1] - y[:, :, 0]
    acquisition = z[:, :, :, 0, :] - y[:, :, 0, None, None]
    loss = y[:, :, 1, None, None] - z[:, :, :, 1, :]
    signed = (acquisition + loss) / 2.
    drift = (acquisition - loss) / 2.
    return {
        "stock_levels": y, "stock_response": response, "counterfactual_levels": z,
        "acquisition": acquisition, "loss": loss, "signed_transport": signed, "drift": drift,
        "W_minus_C": signed[..., 0] - signed[..., 1],
        "union_minus_W_minus_C": signed[..., 2] - signed[..., 0] - signed[..., 1],
    }


def article_draws(articles):
    return np.random.Generator(np.random.PCG64(SEED)).integers(0, articles, (DRAWS, articles), dtype=np.int64)


def summaries(columns, draws):
    names = tuple(columns)
    values = np.stack(tuple(columns.values()), axis=-1)
    require(values.shape == (draws.shape[1], len(FITS), len(names)) and draws.shape == (DRAWS, len(values))
            and np.isfinite(values).all(), "bootstrap lost the exact paired article or fixed fit axes")
    paired = values.mean(axis=1)
    points = paired.mean(axis=0)
    by_fit = values.mean(axis=0)
    # Chunk only the statistic columns. Every statistic sees the same sampled articles.
    draws_by_name = np.concatenate([paired[:, start:start + 8][draws].mean(axis=1)
                                   for start in range(0, len(names), 8)], axis=1)
    quantiles = np.quantile(draws_by_name, [.025, .975], axis=0).T
    require(np.isfinite(draws_by_name).all(), "nonfinite whole-article bootstrap")
    estimates = {
        key: {"mean": float(points[i]), "pointwise_ci95": quantiles[i].tolist(),
              "by_fit": dict(zip(map(str, FITS), by_fit[:, i].tolist(), strict=True))} for i, key in enumerate(names)
    }
    return estimates, draws_by_name


def describe(derivation, draws):
    columns = {"stock": derivation["stock_response"]}
    for h, host in enumerate(HOSTS):
        columns[f"stock:{host}"] = derivation["stock_levels"][:, :, h]
    endpoints = ("acquisition", "loss", "signed_transport", "drift")
    for c, cut in enumerate(CUTS):
        for key in ("W_minus_C", "union_minus_W_minus_C"):
            columns[f"{cut}:{key}"] = derivation[key][:, :, c]
        for a, group in enumerate(GROUPS):
            for key in endpoints:
                columns[f"{cut}:{group}:{key}"] = derivation[key][:, :, c, a]
            for h, host in enumerate(HOSTS):
                columns[f"{cut}:{group}:patched:{host}"] = derivation["counterfactual_levels"][:, :, c, h, a]
    estimates, _ = summaries(columns, draws)
    return {
        "stock_sham_minus_removed": estimates["stock"],
        "stock_likelihood": {host: estimates[f"stock:{host}"] for host in HOSTS},
        "cuts": {
            cut: {"groups": {group: {**{key: estimates[f"{cut}:{group}:{key}"] for key in endpoints},
                                   "patched_likelihood": {host: estimates[f"{cut}:{group}:patched:{host}"] for host in HOSTS}}
                             for group in GROUPS},
                  **{key: estimates[f"{cut}:{key}"] for key in ("W_minus_C", "union_minus_W_minus_C")}}
            for cut in CUTS},
    }


def simultaneous(derivation, draws):
    cut = CUTS.index("post_block16")
    data = dict(zip(PRIMARY, (derivation["signed_transport"][:, :, cut, 0], derivation["W_minus_C"][:, :, cut],
                              derivation["signed_transport"][:, :, cut, 2]), strict=True))
    estimated, draws_matrix = summaries(data, draws)
    center = np.asarray([estimated[name]["mean"] for name in PRIMARY])
    radius = float(np.quantile(np.max(np.abs(draws_matrix - center), axis=1), .95))
    return {"cut": "post_block16", "metric": "mean", "family": list(PRIMARY),
            "method": "unstudentized_max_abs_centered_whole_article_bootstrap", "simultaneous_radius": radius,
            "estimates": {key: {**estimated[key], "simultaneous_ci95": [float(center[i] - radius), float(center[i] + radius)]}
                          for i, key in enumerate(PRIMARY)}}


def decide(stock, primary):
    stock_ok = (stock["mean"] >= STOCK_TARGET and stock["pointwise_ci95"][0] > 0.
                and all(point > 0. for point in stock["by_fit"].values()))
    estimates = primary["estimates"]
    witness = estimates["W"]
    sign_checks = {name: {
        "simultaneous_lower_positive": estimates[name]["simultaneous_ci95"][0] > 0.,
        "positive_in_all_three_fits": all(point > 0. for point in estimates[name]["by_fit"].values())}
        for name in ("W", "W_minus_C")}
    transport = stock_ok and witness["mean"] >= TRANSPORT_TARGET and all(
        all(checks.values()) for checks in sign_checks.values())
    lower, upper = estimates["union"]["simultaneous_ci95"]
    union_inside = -EQUIVALENCE < lower and upper < EQUIVALENCE
    return {"stock_gate_passed": stock_ok, "stock_target": STOCK_TARGET,
            "witness_mean_passed": witness["mean"] >= TRANSPORT_TARGET, "witness_target": TRANSPORT_TARGET,
            "primary_sign_checks": sign_checks, "source_transport_passed": transport,
            "union_equivalence_halfwidth": EQUIVALENCE,
            "union_interval_within_equivalence": union_inside,
            "union_practically_equivalent_to_zero": stock_ok and union_inside}


def analyze(stocks, edits):
    require(set(stocks) == set(edits) == set(METRICS), "the registered likelihood summaries are incomplete")
    data = {key: raw_contrasts(stocks[key], edits[key]) for key in METRICS}
    require(len({value["stock_response"].shape for value in data.values()}) == 1,
            "answer metrics have different article rosters")
    draws = article_draws(len(stocks["mean"]))
    measurements = {key: describe(value, draws) for key, value in data.items()}
    primary = simultaneous(data["mean"], draws)
    return {"bootstrap": {"unit": "whole_article", "draws": DRAWS, "seed": SEED, "generator": "PCG64",
                          "fixed_fits_averaged_within_article": True},
            "units": {"mean": "nats_per_answer_token", "first": "nats_first_answer_token", "summed": "nats_answer"},
            "measures": measurements, "primary": primary,
            "decision": decide(measurements["mean"]["stock_sham_minus_removed"], primary)}
