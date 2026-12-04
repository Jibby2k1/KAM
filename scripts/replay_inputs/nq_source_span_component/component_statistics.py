"""Whole-family inference for the prospective crossed source-bank comparison."""

import numpy as np


SEEDS = (731201, 731211, 731221)
LINEAR, SILU = "top4-linear", "top4-silu"
FOCAL = (SILU, 256)
STATES = {
    "focal": (FOCAL,),
    "late": ((LINEAR, 256), FOCAL),
    "both_ages": ((LINEAR, 64), (LINEAR, 256), (SILU, 64), FOCAL),
}
HOSTS = ("removed", "sham")
BANKS = ("W", "C", "union")
BANDS = ("2k-4k", "4k-8k")
COMPONENTS = ("residual", "adapter")
ARTICLES_PER_BAND = 48
DRAWS, DRAW_SEED = 20_000, 901279
WITNESS_TARGET, SPECIFICITY_TARGET = .10, .05


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def signed_tables(likelihoods, *, branch, states, seeds, bands):
    require(branch in STATES and tuple(states) == STATES[branch] and tuple(seeds) == SEEDS and tuple(bands) == BANDS,
            "state roster differs from the locked component branch")
    expected = (2 * ARTICLES_PER_BAND, len(SEEDS), len(states), len(BANKS), len(HOSTS), 2, 2)
    require(type(likelihoods) is np.ndarray and likelihoods.dtype == np.float64 and likelihoods.shape == expected
            and np.isfinite(likelihoods).all() and np.all(likelihoods <= 0.0),
            "expected exact finite nonpositive likelihoods in the article, model, bank, host, residual and write axes")
    y00, y10 = likelihoods[..., 0, 0], likelihoods[..., 1, 0]
    y01, y11 = likelihoods[..., 0, 1], likelihoods[..., 1, 1]
    edges = np.stack((np.stack((y10 - y00, y11 - y01), axis=-1),
                      np.stack((y01 - y00, y11 - y10), axis=-1)), axis=-2)
    allocation = edges.mean(axis=-1)
    joint = y11 - y00
    require(np.allclose(allocation.sum(axis=-1), joint, atol=1e-12, rtol=1e-12),
            "conditional residual and write allocations do not sum to the signed native bank effect")
    signed = allocation.mean(axis=-2)
    return {"edges": edges, "allocation": allocation, "joint_by_host": joint,
            "interaction": (y11 - y10) - (y01 - y00), "signed": signed,
            "specificity": signed[..., 0, :] - signed[..., 1, :],
            "union_interaction": signed[..., 2, :] - signed[..., 0, :] - signed[..., 1, :]}


def columns(data, states):
    focal_id = states.index(FOCAL)
    result = {}
    for c, name in enumerate(COMPONENTS):
        result[f"{name}:witness"] = data["signed"][:, :, focal_id, 0, c]
        result[f"{name}:specificity"] = data["specificity"][:, :, focal_id, c]
    result["adapter_minus_residual:specificity"] = (
        result["adapter:specificity"] - result["residual:specificity"]
    )
    extra_witness = {}
    if (LINEAR, 256) in states:
        linear_id = states.index((LINEAR, 256))
        for c, name in enumerate(COMPONENTS):
            key = f"{name}:late_silu_minus_linear"
            result[key] = data["specificity"][:, :, focal_id, c] - data["specificity"][:, :, linear_id, c]
            extra_witness[key] = data["signed"][:, :, focal_id, 0, c] - data["signed"][:, :, linear_id, 0, c]
    if (LINEAR, 64) in states:
        early_linear = states.index((LINEAR, 64))
        early_silu = states.index((SILU, 64))
        for c, name in enumerate(COMPONENTS):
            later = f"{name}:late_silu_minus_linear"
            key = f"{name}:learning_interaction"
            result[key] = result[later] - (data["specificity"][:, :, early_silu, c] -
                                           data["specificity"][:, :, early_linear, c])
            extra_witness[key] = extra_witness[later] - (data["signed"][:, :, early_silu, 0, c] -
                                                        data["signed"][:, :, early_linear, 0, c])
    return result, extra_witness


def strengths(values):
    return {"mean": float(values.mean()), "by_fit": dict(zip(map(str, SEEDS), values.mean(axis=0).tolist(), strict=True)),
            "by_width": {name: float(values[n * ARTICLES_PER_BAND:(n + 1) * ARTICLES_PER_BAND].mean())
                         for n, name in enumerate(BANDS)}}


def infer(primary):
    names = tuple(primary)
    article = np.stack([primary[key].mean(axis=1) for key in names], axis=-1)
    point = article.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    draws = np.concatenate([
        rng.integers(start, start + ARTICLES_PER_BAND, size=(DRAWS, ARTICLES_PER_BAND))
        for start in (0, ARTICLES_PER_BAND)
    ], axis=1)
    sample = article[draws].mean(axis=1)
    radius = float(np.quantile(np.max(np.abs(sample - point), axis=1), .95))
    return {"family": list(names), "method": "max_abs_centered_paired_width_stratified_article_bootstrap",
            "radius": radius, "estimates": {
                name: {**strengths(primary[name]), "simultaneous_ci95": [float(point[i] - radius), float(point[i] + radius)]}
                for i, name in enumerate(names)
            }}


def classify(inference, witness_drivers):
    estimates = inference["estimates"]
    decisions = {}
    for name in COMPONENTS:
        witness, specific = (estimates[f"{name}:{kind}"] for kind in ("witness", "specificity"))
        support = (witness["mean"] >= WITNESS_TARGET and all(
            item["simultaneous_ci95"][0] > 0 and all(x > 0 for x in item["by_fit"].values())
            and all(x > 0 for x in item["by_width"].values()) for item in (witness, specific)))
        decisions[name] = {"material_specific_transport": support,
                           "witness_equivalent_to_zero": inside(witness["simultaneous_ci95"]),
                           "specificity_equivalent_to_zero": inside(specific["simultaneous_ci95"])}
    lower, upper = estimates["adapter_minus_residual:specificity"]["simultaneous_ci95"]
    relative = {"adapter_dominant": decisions["adapter"]["material_specific_transport"] and lower > SPECIFICITY_TARGET,
                "residual_dominant": decisions["residual"]["material_specific_transport"] and upper < -SPECIFICITY_TARGET,
                "specificity_difference_equivalent_to_zero": inside((lower, upper))}
    for key, witness in witness_drivers.items():
        item = estimates[key]
        item["witness_only_contrast"] = strengths(witness)
        decisions[key] = {"gain_supported": item["mean"] >= SPECIFICITY_TARGET
                          and item["simultaneous_ci95"][0] > 0
                          and all(x > 0 for x in item["by_fit"].values())
                          and all(x > 0 for x in item["witness_only_contrast"]["by_fit"].values()),
                          "practically_equivalent": inside(item["simultaneous_ci95"])}
    return {"component_decisions": decisions, "relative_specificity": relative}


def inside(bounds):
    return -SPECIFICITY_TARGET < bounds[0] <= bounds[1] < SPECIFICITY_TARGET


def describe(data, states):
    estimates = {}
    for k, (arm, age) in enumerate(states):
        estimates[f"{arm}:{age}"] = {}
        for c, name in enumerate(COMPONENTS):
            lane = {f"{kind}_transport": strengths(data["signed"][:, :, k, g, c])
                    for g, kind in enumerate(BANKS)}
            lane["specificity"] = strengths(data["specificity"][:, :, k, c])
            lane["union_minus_individual_banks"] = strengths(data["union_interaction"][:, :, k, c])
            lane["bank_hosts"] = {group: {host: {
                "allocated_signed_edge": strengths(data["allocation"][:, :, k, g, h, c]),
                "low_other_component_edge": strengths(data["edges"][:, :, k, g, h, c, 0]),
                "high_other_component_edge": strengths(data["edges"][:, :, k, g, h, c, 1]),
                "native_full_bank_contrast": strengths(data["joint_by_host"][:, :, k, g, h]),
                "component_interaction": strengths(data["interaction"][:, :, k, g, h]),
            } for h, host in enumerate(HOSTS)} for g, group in enumerate(BANKS)}
            estimates[f"{arm}:{age}"][name] = lane
    return estimates


def analyze(likelihoods, *, branch, states, seeds, bands):
    data = signed_tables(likelihoods, branch=branch, states=states, seeds=seeds, bands=bands)
    primary, witness_drivers = columns(data, states)
    inference = infer(primary)
    return {"study": "kam-nq-source-component-whole-article-statistics-v1",
            "branch": branch, "states": list(states), "source_families": 2 * ARTICLES_PER_BAND,
            "band_counts": dict.fromkeys(BANDS, ARTICLES_PER_BAND), "fit_seeds": list(SEEDS),
            "units": "teacher_forced_nats_per_answer_token", "draws": DRAWS, "bootstrap_seed": DRAW_SEED,
            "primary": inference, "decision": classify(inference, witness_drivers),
            "all_states": describe(data, states)}
