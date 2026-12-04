"""Score sealed fixed-route donor margins after owner-only orientation."""

import numpy as np


SEEDS = (731201, 731211, 731221)
FAMILIES, WORLDS, MIRRORS = 48, 3, 2
FACTUAL, CHANGED, SAME_ANSWER = range(WORLDS)
DRAWS, DRAW_SEED = 20_000, 805919
MIN_COMPETENT, MIN_MARGIN, MIN_SWITCH = 20, .20, .10
DIRECTIONS = ("factual_to_changed", "changed_to_factual")
JOINT_METRICS = ("joint_adjusted_margin", *DIRECTIONS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_stock(role, signs, eligible, archived_stock):
    role, signs, eligible = (np.asarray(value) for value in (role, signs, eligible))
    stock = np.asarray(archived_stock, dtype=np.float64)
    require(role.shape == (FAMILIES, WORLDS) and np.issubdtype(role.dtype, np.integer)
            and np.all(np.sort(role, axis=-1) == np.arange(WORLDS)),
            "each source role row must map factual, changed and same-answer to a permutation of anonymous worlds")
    require(signs.shape == (FAMILIES, MIRRORS) and signs.dtype.kind in "iuf"
            and np.all(np.isin(signs, [-1, 1])) and np.all(signs[:, 0] != signs[:, 1]),
            "the changed answer must have opposite ±1 signs in the two recipient mirrors")
    require(eligible.shape == (FAMILIES,) and eligible.dtype == np.bool_, "eligibility must be a fixed 48-family Boolean roster")
    require(stock.shape == (FAMILIES, len(SEEDS), WORLDS, MIRRORS) and np.isfinite(stock).all(),
            "authenticated stock requires finite margins for all families, fits, anonymous worlds and mirrors")
    ordered = np.stack([np.take(fit_stock, index, axis=1) for fit_stock, index in zip(stock, role, strict=True)])
    return role, signs.astype(np.int8), eligible, stock, ordered


def admit_treatment(values, role, eligible, anonymous_stock):
    tape = np.asarray(values, dtype=np.float64)
    require(tape.shape == (FAMILIES, len(SEEDS), WORLDS, WORLDS, MIRRORS), "the treatment panel has unexpected shape")
    require(np.all(np.isnan(tape[~eligible])) and np.isfinite(tape[eligible]).all(),
            "ineligible treatment cells must be NaN and every eligible cell must be finite")
    worlds = np.arange(WORLDS)
    diagonal = tape[eligible][:, :, worlds, worlds, :]
    reference = anonymous_stock[eligible]
    require(np.array_equal(diagonal, reference) and np.array_equal(np.signbit(diagonal), np.signbit(reference)),
            "same-world treatment margins must exactly replay the archived original values and signed zero")
    return np.stack([np.take(np.take(fit_tape, order, axis=1), order, axis=2)
                     for fit_tape, order in zip(tape, role, strict=True)])


def fit_means(values):
    return {str(seed): float(mean) for seed, mean in zip(SEEDS, values.mean(axis=0), strict=True)}


def interval(draw_means):
    return np.quantile(draw_means, [.025, .975]).tolist()


def rate_for_fits(success):
    families = len(success)
    count = int(success.sum())
    return {"families": families, "fit_family_presentations": families * len(SEEDS), "count": count,
            "rate": count / (families * len(SEEDS)) if families else None,
            "count_by_seed": {str(seed): int(value) for seed, value in zip(SEEDS, success.sum(axis=0), strict=True)}}


def measure(values, draws):
    per_family = values.mean(axis=1)
    return {"mean": float(per_family.mean()), "mean_by_seed": fit_means(values),
            "pointwise_95_interval": interval(per_family[draws].mean(axis=1))}


def stock_summary(stock_correct):
    return {"factual": rate_for_fits(stock_correct[:, :, FACTUAL]),
            "changed": rate_for_fits(stock_correct[:, :, CHANGED]),
            "same_answer": rate_for_fits(stock_correct[:, :, SAME_ANSWER]),
            "joint": rate_for_fits(stock_correct[:, :, :2].all(axis=-1)),
            "strict_joint_all_fits_families": int(stock_correct[:, :, :2].all(axis=(1, 2)).sum())}


def paired_margin(candidate, control, draws):
    return {"true": measure(candidate, draws), "sham": measure(control, draws),
            "adjusted": measure(candidate - control, draws)}


def strict_fact(margin, changed_sign):
    signed = margin * changed_sign
    return (signed > 0).all(axis=-1).astype(np.int8) - (signed < 0).all(axis=-1).astype(np.int8)


def same_answer_comparison(first, second, changed_sign, draws):
    first_choice, second_choice = (strict_fact(margins, changed_sign) for margins in (first, second))
    # Both donors express the factual answer. Align the margin to that answer
    # even when it is the opposite of the changed recipient's own source fact.
    first_margin, second_margin = [(-changed_sign * margins).mean(axis=-1) for margins in (first, second)]
    return {"first_donor_factual_margin": measure(first_margin, draws),
            "second_donor_factual_margin": measure(second_margin, draws),
            "second_minus_first_factual_margin": measure(second_margin - first_margin, draws),
            "first_donor_strict_factual": rate_for_fits(first_choice == -1),
            "second_donor_strict_factual": rate_for_fits(second_choice == -1),
            "strict_decision_state_changes": rate_for_fits(first_choice != second_choice),
            "opposing_strict_decision_switches": rate_for_fits(first_choice * second_choice == -1)}


def switch_summary(candidate, control, competent):
    strict_true, strict_sham = candidate[competent], control[competent]
    effect = strict_true.astype(np.int8) - strict_sham.astype(np.int8)
    return {"true": rate_for_fits(strict_true), "sham": rate_for_fits(strict_sham),
            "adjusted": {"mean": float(effect.mean()) if len(effect) else None,
                         "mean_by_seed": fit_means(effect) if len(effect) else None,
                         "pointwise_95_interval": None, "simultaneous_95_interval": None}}


def switch_bootstrap(candidate, control, competent, draws):
    counts = competent[draws].sum(axis=1)
    require(np.all(counts > 0), "a registered eligible-family draw omitted the entire stock-competent cohort")
    differences = (candidate.astype(np.int8) - control.astype(np.int8)).sum(axis=1) * competent
    # Sum counts first, then divide by sampled families and fixed fits. A
    # constant per-family risk difference stays constant even as counts vary.
    return differences[draws].sum(axis=1) / (len(SEEDS) * counts)


def simultaneous_interval(means, bootstrapped):
    active = np.ptp(bootstrapped, axis=0) > 0
    deviations = np.zeros(len(means), dtype=np.float64)
    if active.any():
        deviations[active] = bootstrapped[:, active].std(axis=0)
        standardized = np.abs((bootstrapped[:, active] - means[active]) / deviations[active])
        multiplier = float(np.quantile(standardized.max(axis=1), .95))
    else:
        multiplier = 0.
    widths = multiplier * deviations
    return np.stack((means - widths, means + widths), axis=-1).tolist(), deviations.tolist(), multiplier


def score(true, sham, role, signs, eligible, archived_stock, *, technical_fidelity_pass):
    """Reduce anonymous tapes to aggregate metrics without returning family rows.

    `role[j]` maps factual, changed and same-answer to both anonymous world
    axes for family j. The mirrors retain their original order. `signs[j]`
    aligns the changed answer to the recipient's own A/B display. Caller
    provides authenticated raw margins and a separate native fidelity verdict.
    """
    require(type(technical_fidelity_pass) is bool, "technical fidelity requires an explicit Boolean verdict")
    role, signs, eligible, stock, ordered = validate_stock(role, signs, eligible, archived_stock)
    gold_sign = signs[:, None, None, :] * np.array([-1, 1, -1])[None, None, :, None]
    correct = (ordered * gold_sign > 0).all(axis=-1)
    eligible_correct = correct[eligible]
    competent = eligible_correct[:, :, :2].all(axis=(1, 2))
    n_eligible, n_competent = int(eligible.sum()), int(competent.sum())
    counts = {"families": FAMILIES, "eligible_families": n_eligible, "ineligible_families": FAMILIES - n_eligible,
              "stock_competent_eligible_families": n_competent, "eligible_below_stock_competence": n_eligible - n_competent,
              "minimum_stock_competent_eligible_families": MIN_COMPETENT, "fixed_seeds": list(SEEDS)}
    decision = {"status": "technical_fidelity_failed", "evaluated": False, "directional_donor_effect_pass": False,
                "bidirectional_switch_pass": False, "advances": False, "checks": None}
    result = {"counts": counts, "stock": {"all_families": stock_summary(correct), "eligible": stock_summary(eligible_correct)},
              "margin": None, "switch": None, "same_answer": None, "bootstrap": None, "decision": decision}
    if not technical_fidelity_pass:
        return result

    true, sham = (admit_treatment(tape, role, eligible, stock)[eligible] for tape in (true, sham))
    if not n_eligible:
        decision["status"] = "no_eligible_families"
        return result

    orient = signs[eligible, None, :]
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(n_eligible, size=(DRAWS, n_eligible))
    exact_self = true[:, :, (FACTUAL, CHANGED), (FACTUAL, CHANGED), :]
    true_swap = true[:, :, (FACTUAL, CHANGED), (CHANGED, FACTUAL), :]
    sham_swap = sham[:, :, (FACTUAL, CHANGED), (CHANGED, FACTUAL), :]
    donor_sign = orient[:, :, None, :] * np.array([1, -1])[None, None, :, None]
    true_effect = ((true_swap - exact_self) * donor_sign).mean(axis=-1)
    sham_effect = ((sham_swap - exact_self) * donor_sign).mean(axis=-1)
    joint_true, joint_sham = true_effect.mean(axis=-1), sham_effect.mean(axis=-1)
    result["margin"] = {"joint": paired_margin(joint_true, joint_sham, draws)}
    result["margin"].update({name: paired_margin(true_effect[:, :, i], sham_effect[:, :, i], draws)
                             for i, name in enumerate(DIRECTIONS)})
    result["margin"]["joint"]["adjusted"]["simultaneous_95_interval"] = None

    true_strict = (donor_sign * true_swap > 0).all(axis=-1)
    sham_strict = (donor_sign * sham_swap > 0).all(axis=-1)
    result["switch"] = {name: switch_summary(true_strict[:, :, i], sham_strict[:, :, i], competent)
                        for i, name in enumerate(DIRECTIONS)}
    result["same_answer"] = {
        "factual_recipient_same_answer_donor_minus_self": same_answer_comparison(
            true[:, :, FACTUAL, FACTUAL, :], true[:, :, FACTUAL, SAME_ANSWER, :], orient, draws),
        "changed_recipient_same_answer_donor_minus_factual_donor": same_answer_comparison(
            true[:, :, CHANGED, FACTUAL, :], true[:, :, CHANGED, SAME_ANSWER, :], orient, draws),
        "orientation": "positive margins favor the factual donor answer in the recipient order",
        "strict_states": "factual on both mirrors, changed on both mirrors, or indeterminate (split or tied)",
    }
    result["bootstrap"] = {"paired_whole_family_draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64",
                           "sampling_population": "eligible families with three fixed fits",
                           "switch_sampling": "competent subset of the same resampled eligible families",
                           "simultaneous_family": list(JOINT_METRICS), "simultaneous_multiplier": None,
                           "simultaneous_bootstrap_standard_deviations": None}
    if n_competent < MIN_COMPETENT:
        decision["status"] = "insufficient_stock_competence"
        return result

    joint = result["margin"]["joint"]["adjusted"]
    switches = [result["switch"][name]["adjusted"] for name in DIRECTIONS]
    margin_boot = (joint_true - joint_sham).mean(axis=1)[draws].mean(axis=1)
    switch_draws = [switch_bootstrap(true_strict[:, :, i], sham_strict[:, :, i], competent, draws)
                    for i in range(len(DIRECTIONS))]
    estimates = [joint, *switches]
    bounds, deviations, multiplier = simultaneous_interval(
        np.array([estimate["mean"] for estimate in estimates]), np.column_stack([margin_boot, *switch_draws]))
    for value, bound in zip(estimates, bounds, strict=True):
        value["simultaneous_95_interval"] = bound
    for value, switch_draw in zip(switches, switch_draws, strict=True):
        value["pointwise_95_interval"] = interval(switch_draw)
    result["bootstrap"].update(simultaneous_multiplier=multiplier, simultaneous_bootstrap_standard_deviations=deviations)

    margin_checks = {"adjusted_margin_at_least_0p20_logits": joint["mean"] >= MIN_MARGIN,
                     "simultaneous_lower_positive": joint["simultaneous_95_interval"][0] > 0,
                     "adjusted_margin_positive_in_all_three_fits": all(value > 0 for value in joint["mean_by_seed"].values())}
    switch_checks = {name: {"adjusted_switch_at_least_0p10": row["mean"] >= MIN_SWITCH,
                            "simultaneous_lower_positive": row["simultaneous_95_interval"][0] > 0}
                     for name, row in zip(DIRECTIONS, switches, strict=True)}
    passes_margin = all(margin_checks.values())
    passes_switch = passes_margin and all(all(checks.values()) for checks in switch_checks.values())
    decision.update(status="passes" if passes_switch else "misses_registered_threshold", evaluated=True,
                    directional_donor_effect_pass=passes_margin, bidirectional_switch_pass=passes_switch,
                    advances=passes_switch, checks={"margin": margin_checks, "switch": switch_checks})
    return result
