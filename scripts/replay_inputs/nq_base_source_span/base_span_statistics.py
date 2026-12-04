"""Pure paired inference for the conditional seedless pretrained span control."""
import numpy as np


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGE = 256
BANDS = ("2k-4k", "4k-8k")
HOSTS = ("removed", "sham")
CUTS = ("embedding", "post_block16")
BANKS = ("W", "C", "union")
ENDPOINTS = ("acquisition", "loss", "signed_transport", "host_neutral_drift")
PRIMARY = ("base:W", "base:D", "top4-linear:W", "top4-linear:D", "top4-silu:W", "top4-silu:D")
PREDECESSOR_CONTRASTS = ("late_silu_minus_linear_specificity", "specificity_learning_interaction")
N_PER_BAND = 48
N = 2 * N_PER_BAND
DRAWS, SEED = 20_000, 901303
STOCK_FLOOR, WITNESS_FLOOR, TARGET = .10, .10, .05


def require(value, message):
    if not value:
        raise ValueError(message)


def admit_predecessor(decision):
    """Check the already-authorized scientific trigger and preserve its separate decisions."""
    gates = ("focal_stock_gate_passed", "focal_witness_robust_positive", "focal_specificity_robust_positive",
             "source_transport_replicated")
    require(type(decision) is dict and all(decision.get(name) is True for name in gates),
            "the registered original focal stock, witness and specificity must have replicated")
    architecture = decision.get("architecture_contrasts")
    require(type(architecture) is dict and set(architecture) == set(PREDECESSOR_CONTRASTS),
            "both frozen predecessor architecture contrasts are required")
    inherited = {}
    for name in PREDECESSOR_CONTRASTS:
        item = architecture[name]
        require(type(item) is dict and item.get("gain_supported") is False
                and type(item.get("practically_equivalent")) is bool
                and type(item.get("positive_threshold_excluded")) is bool,
                "both frozen predecessor architecture gain gates must have missed")
        equivalent = item["practically_equivalent"]
        excluded = item["positive_threshold_excluded"]
        expected = "practically_equivalent" if equivalent else "positive_threshold_excluded" if excluded else "inconclusive"
        require((not equivalent or excluded) and item.get("classification") == expected,
                "predecessor equivalence, target exclusion and result labels are inconsistent")
        inherited[name] = {"gain_supported": False, "practically_equivalent": equivalent,
                           "positive_threshold_excluded": excluded, "gain_unresolved": not excluded,
                           "classification": expected}
    return {"focal_checks_passed": True, "original_architecture_contrasts": inherited}


def check_arrays(base_stock, base_edited, fitted_stock, fitted_edited, article_bands):
    require(tuple(article_bands) == (BANDS[0],)*N_PER_BAND + (BANDS[1],)*N_PER_BAND,
            "use the exact original 48-then-48 article band order")
    layout = ((base_stock, (N, 2)), (base_edited, (N, 2, 2, 3)), (fitted_stock, (N, 3, 2, 2)),
              (fitted_edited, (N, 3, 2, 2, 2, 3)))
    require(all(type(data) is np.ndarray and data.dtype == np.float64 and data.shape == shape
                and np.isfinite(data).all() and (data <= 0.).all() for data, shape in layout),
            "expected finite nonpositive float64 arrays in the exact seedless base and fixed-fit late axes")
    for stock, edited in ((base_stock, base_edited), (fitted_stock, fitted_edited)):
        require(np.array_equal(edited[..., 0, 0, 2], stock[..., 1])
                and np.array_equal(edited[..., 0, 1, 2], stock[..., 0]),
                "embedding-union means do not reproduce opposite stock on the fixed article grid")


def endpoints(stock, edited):
    acquisition = edited[..., 0, :] - stock[..., 0, None, None]
    loss = stock[..., 1, None, None] - edited[..., 1, :]
    signed = (acquisition + loss) / 2.
    return {"stock_sham_minus_removed": stock[..., 1] - stock[..., 0], "stock_levels": stock,
            "acquisition": acquisition, "loss": loss, "signed_transport": signed,
            "host_neutral_drift": (acquisition - loss) / 2., "specificity": signed[..., 0] - signed[..., 1],
            "union_minus_individual_banks": signed[..., 2] - signed[..., 0] - signed[..., 1]}


def article_draws():
    """Draw complete article rows in the frozen order, with fixed bands in every replicate."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    starts = (0, N_PER_BAND)
    return np.concatenate([rng.integers(start, start + N_PER_BAND, (DRAWS, N_PER_BAND), dtype=np.int64)
                           for start in starts], axis=1)


def primary_columns(base, fitted):
    c = CUTS.index("post_block16")
    base_w = base["signed_transport"][:, c, 0]
    base_d = base["specificity"][:, c]
    result = {"base:W": base_w, "base:D": base_d}
    for a, arm in enumerate(ARMS):
        result[f"{arm}:W"] = fitted["signed_transport"][:, :, a, c, 0] - base_w[:, None]
        result[f"{arm}:D"] = fitted["specificity"][:, :, a, c] - base_d[:, None]
    return result


def paired_summaries(columns, draws):
    """Average fixed fitted contrasts within each article. Leave actual base rows seedless."""
    names = tuple(columns)
    article_values, by_fit = [], {}
    for name, values in columns.items():
        require(values.shape in ((N,), (N, len(SEEDS))) and np.isfinite(values).all(),
                "expected an article vector or the same paired fixed fit block")
        if values.ndim == 2:
            article_values.append(values.mean(axis=1))
            by_fit[name] = dict(zip(map(str, SEEDS), values.mean(axis=0).tolist(), strict=True))
        else:
            article_values.append(values)
    article = np.stack(article_values, axis=-1)
    center = article.mean(axis=0)
    # Limit each temporary to four columns rather than expanding the whole descriptive grid.
    samples = np.concatenate([article[:, start:start + 4][draws].mean(axis=1)
                              for start in range(0, len(names), 4)], axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0).T
    means_by_width = [article[i * N_PER_BAND:(i + 1) * N_PER_BAND].mean(axis=0) for i in range(len(BANDS))]
    results = {}
    for i, name in enumerate(names):
        estimate = {"mean": float(center[i]), "pointwise_ci95": bounds[i].tolist(),
                    "by_width": {band: float(values[i]) for band, values in zip(BANDS, means_by_width, strict=True)}}
        if name in by_fit:
            estimate["by_fit"] = by_fit[name]
        results[name] = estimate
    return results, samples


def simultaneous(base, fitted, draws):
    estimates, samples = paired_summaries(primary_columns(base, fitted), draws)
    center = np.array([estimates[name]["mean"] for name in PRIMARY])
    radius = float(np.quantile(np.max(np.abs(samples - center), axis=1), .95))
    for i, name in enumerate(PRIMARY):
        estimates[name]["simultaneous_ci95"] = [float(center[i] - radius), float(center[i] + radius)]
    return {"family": list(PRIMARY), "method": "max_abs_centered_paired_width_stratified_article_bootstrap",
            "common_radius": radius, "estimates": estimates}


def describe(base, fitted, draws):
    models = {"base": base, **{arm: {key: values[:, :, a] for key, values in fitted.items()}
                             for a, arm in enumerate(ARMS)}}
    columns = {}
    for model, data in models.items():
        columns[model, "stock_sham_minus_removed"] = data["stock_sham_minus_removed"]
        for h, host in enumerate(HOSTS):
            columns[model, "stock", host] = data["stock_levels"][..., h]
        for c, cut in enumerate(CUTS):
            for label in ("specificity", "union_minus_individual_banks"):
                columns[model, cut, label] = data[label][..., c]
            for g, group in enumerate(BANKS):
                for label in ENDPOINTS:
                    columns[model, cut, group, label] = data[label][..., c, g]
    estimates, _ = paired_summaries(columns, draws)
    return {model: {"stock_sham_minus_removed": estimates[model, "stock_sham_minus_removed"],
                    "stock_log_likelihood": {host: estimates[model, "stock", host] for host in HOSTS},
                    "cuts": {cut: {"specificity": estimates[model, cut, "specificity"],
                                   "union_minus_individual_banks": estimates[model, cut, "union_minus_individual_banks"],
                                   "banks": {group: {label: estimates[model, cut, group, label]
                                                     for label in ENDPOINTS} for group in BANKS}}
                             for cut in CUTS}}
            for model in models}


def inside(interval):
    lo, hi = interval
    return -TARGET < lo <= hi < TARGET


def base_decision(base_stock, primary):
    witness, specificity = primary["base:W"], primary["base:D"]
    stock_ok = (base_stock["mean"] >= STOCK_FLOOR and base_stock["pointwise_ci95"][0] > 0.
                and all(value > 0. for value in base_stock["by_width"].values()))
    witness_ok = (witness["mean"] >= WITNESS_FLOOR and witness["simultaneous_ci95"][0] > 0.
                  and all(value > 0. for value in witness["by_width"].values()))
    specificity_ok = (specificity["simultaneous_ci95"][0] > 0.
                      and all(value > 0. for value in specificity["by_width"].values()))
    return {"stock_gate_passed": stock_ok, "witness_gate_passed": witness_ok,
            "specificity_gate_passed": specificity_ok, "sufficiency_supported": stock_ok and witness_ok and specificity_ok}


def fitted_decision(witness, specificity):
    compared = {"W": witness, "D": specificity}
    bounds = {name: item["simultaneous_ci95"] for name, item in compared.items()}
    fit_positive = {name: all(value > 0. for value in item["by_fit"].values()) for name, item in compared.items()}
    fit_negative = {name: all(value < 0. for value in item["by_fit"].values()) for name, item in compared.items()}
    increment = specificity["mean"] >= TARGET and all(lo > 0. for lo, _ in bounds.values()) and all(fit_positive.values())
    attenuation = specificity["mean"] <= -TARGET and all(hi < 0. for _, hi in bounds.values()) and all(fit_negative.values())
    equivalent = all(inside(interval) for interval in bounds.values())
    target_excluded = {name: hi < TARGET for name, (_, hi) in bounds.items()}
    specificity_includes_target = bounds["D"][0] <= TARGET <= bounds["D"][1]
    gain_unresolved = not increment and not target_excluded["D"]
    state = ("net_increment" if increment else "net_attenuation" if attenuation else "practically_equivalent" if equivalent
             else "positive_specificity_target_excluded" if target_excluded["D"] else "practical_gain_unresolved")
    return {"classification": state, "net_increment_supported": increment, "net_attenuation_supported": attenuation,
            "practically_equivalent": equivalent, "positive_target_excluded_by_contrast": target_excluded,
            "specificity_interval_includes_positive_target": specificity_includes_target,
            "practical_gain_unresolved": gain_unresolved, "positive_in_each_fit_by_contrast": fit_positive,
            "negative_in_each_fit_by_contrast": fit_negative}


def classify(base_stock, primary):
    estimates = primary["estimates"]
    base = base_decision(base_stock, estimates)
    arms = {arm: fitted_decision(estimates[f"{arm}:W"], estimates[f"{arm}:D"]) for arm in ARMS}
    shared = base["sufficiency_supported"] and all(result["practically_equivalent"] for result in arms.values())
    return {"base": base, "fitted_arms": arms, "base_sufficiency_and_both_arms_equivalent": shared,
            "architecture_advantage_lane_closed_by_equivalence": shared,
            "individual_arm_pass_establishes_silu_advantage": False,
            "fitted_contribution_claim_requires_reserved_replication": True}


def analyze(base_stock, base_edited, fitted_stock, fitted_edited, *, article_bands, predecessor_decision):
    """Produce aggregate-only outcomes for the same article order and the fixed late arm pairs."""
    trigger = admit_predecessor(predecessor_decision)
    check_arrays(base_stock, base_edited, fitted_stock, fitted_edited, article_bands)
    base = endpoints(base_stock, base_edited)
    fitted = endpoints(fitted_stock, fitted_edited)
    draws = article_draws()
    primary = simultaneous(base, fitted, draws)
    states = describe(base, fitted, draws)
    decisions = classify(states["base"]["stock_sham_minus_removed"], primary)
    return {"study": "kam-nq-pretrained-span-paired-estimator-v1", "trigger": trigger,
            "scope": {"article_role": "reused_after_effect_based_predecessor_trigger",
                      "analysis": "prospective_secondary_conditional_control",
                      "coverage": "conditional_on_fixed_fits_and_article_sampling",
                      "selective_coverage_after_trigger_asserted": False,
                      "contrast": "complete_frozen_adapted_reader_and_native_source_states_minus_pretrained",
                      "free_generation_scored": False, "primary_cut": "post_block16"},
            "articles": N, "by_width_count": dict.fromkeys(BANDS, N_PER_BAND), "base_measurements_per_article": 1,
            "fitted_fit_seeds": list(SEEDS), "fitted_arms": list(ARMS), "fitted_age": AGE,
            "units": "teacher_forced_nats_per_answer_token", "bootstrap": {"draws": DRAWS, "seed": SEED,
                "generator": "PCG64", "unit": "whole_article", "bands_in_rng_order": list(BANDS),
                "article_draws_per_band": N_PER_BAND, "base_and_six_fitted_states_paired": True},
            "thresholds": {"base_stock": STOCK_FLOOR, "base_witness": WITNESS_FLOOR, "arm_specificity": TARGET,
                           "equivalence_halfwidth": TARGET},
            "embedding_union_numeric_means_match_opposite_stocks": True,
            "primary": primary, "descriptive": states, "decision": decisions}
