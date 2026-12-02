"""Registered E436 paired effects with one outcome per complete triplet."""

from collections import Counter

import numpy as np

from arithmetic_e436 import COMMUTATIVE, correct, correct_grounded, execute_completion
from custody_e436 import ROLES
from e424_io import need

DRAWS = 20000
BOOTSTRAP_SEED = 436013


def operand_values_agree(output, reference):
    if output.binary is None:
        return False
    actual, expected = output.binary.numeric, reference.numeric
    if reference.operation in COMMUTATIVE:
        return sorted(actual) == sorted(expected)
    return actual == expected


def row_outcomes(author, case):
    base, modified, sham = (execute_completion(author, row["completion"]) for row in case.predictions)
    old, changed, sham_answer = case.targets
    rbase, rmodified, rsham = case.references
    correct_o = correct(base, old)
    correct_e = correct(modified, changed)
    stale_e = correct(modified, old)
    correct_s = correct(sham, sham_answer)
    need(old == sham_answer and old != changed and not (correct_e and stale_e), "e436-injective-target-contrast")
    grounded_o = correct_grounded(base, old, rbase)
    grounded_e = correct_grounded(modified, changed, rmodified)
    grounded_s = correct_grounded(sham, sham_answer, rsham)
    outcomes = {
        "original_author_correct": correct_o, "operand_author_correct_changed": correct_e,
        "operand_author_correct_stale": stale_e, "sham_author_correct_original": correct_s,
        "sham_author_matches_changed_auxiliary": correct(sham, changed),
        "operand_changed_minus_same_completion_stale": int(correct_e) - int(stale_e),
        "sham_minus_original_author_accuracy": int(correct_s) - int(correct_o),
        "sham_same_executable_value_as_original": base.author_value is not None
                                                 and base.author_value == sham.author_value,
        "original_reference_grounded_correct": grounded_o,
        "operand_reference_grounded_changed_correct": grounded_e,
        "sham_reference_grounded_original_correct": grounded_s,
        "author_correct_switch_original_and_operand": correct_o and correct_e,
        "exact_reference_grounded_correct_switch": grounded_o and grounded_e,
        "author_correct_triplet": correct_o and correct_e and correct_s,
        "exact_reference_grounded_correct_triplet": grounded_o and grounded_e and grounded_s,
    }
    for key, fit, ref in zip(("original", "operand", "sham"), (base, modified, sham),
                             case.references, strict=True):
        outcomes[f"{key}_reference_operator_match"] = fit.binary is not None and fit.binary.operation == ref.operation
        outcomes[f"{key}_reference_operand_values_match"] = operand_values_agree(fit, ref)
        outcomes[f"{key}_outside_or_invalid_parse"] = fit.status in ("invalid", "outside_registered_binary_arithmetic")
        outcomes[f"{key}_explicit_abstention"] = fit.status == "abstain"
        outcomes[f"{key}_author_executable_in_registered_scope"] = fit.author_value is not None
        outcomes[f"{key}_author_rational_disagreement"] = fit.author_value is not None and fit.author_value != fit.exact_value
    return outcomes, (base.status, modified.status, sham.status)


class ReportBootstrap:
    def __init__(self, components, draws=DRAWS, seed=BOOTSTRAP_SEED):
        unique, self.groups, sizes = np.unique(components, return_inverse=True, return_counts=True)
        n = len(unique)
        need(n > 1 and draws > 1, "e436-several-conservative-components")
        self.group_sizes = sizes
        self.draws = draws
        self.sample = np.random.Generator(np.random.PCG64(seed)).multinomial(n, np.full(n, 1. / n), size=draws)

    def describe(self, values, allowed):
        need(values.shape == allowed.shape == self.groups.shape and values.ndim == 1
             and np.isfinite(values).all(), "e436-complete-paired-statistic-shape")
        n = int(allowed.sum())
        cols = len(self.group_sizes)
        ordinary = values[allowed]
        group_totals = np.bincount(self.groups[allowed], weights=ordinary, minlength=cols)
        subgroup = np.bincount(self.groups[allowed], minlength=cols)
        denominators = self.sample @ subgroup
        valid = denominators > 0
        numerator = int(ordinary.sum())
        count_groups = int(np.count_nonzero(subgroup))
        result = {"cases": n, "report_components_represented": count_groups, "numerator": numerator,
                  "point_pp": 100. * numerator / n if n else None, "finite_resamples": int(valid.sum()),
                  "dropped_zero_denominator_resamples": self.draws - int(valid.sum()),
                  "paired_cluster95_pp": None, "paired_cluster_one_sided_lower95_pp": None}
        if n and valid.any():
            boot = 100. * (self.sample[valid] @ group_totals) / denominators[valid]
            result["paired_cluster95_pp"] = np.quantile(boot, [.025, .975]).tolist()
            result["paired_cluster_one_sided_lower95_pp"] = float(np.quantile(boot, .05))
        return result


def decide(primary, sham):
    n = primary["cases"]
    need(n > 0 and sham["cases"] == n and primary["paired_cluster95_pp"] is not None
         and sham["paired_cluster_one_sided_lower95_pp"] is not None,
         "e436-full-denominator-registered-metrics")
    points, interval, control = (primary["numerator"] * 20 >= n,
                                 primary["paired_cluster95_pp"][0] > 0.,
                                 sham["paired_cluster_one_sided_lower95_pp"] > -5.)
    return {"passes": points and interval and control, "effect_at_least_five_pp": points,
            "paired_effect_lower95_above_zero": interval,
            "paired_sham_one_sided_lower_above_minus_five_pp": control}


def grade(author, cases, separated=None, *, draws=DRAWS):
    pairs, states = zip(*(row_outcomes(author, case) for case in cases), strict=True)
    n = len(cases)
    metrics = {key: np.asarray([int(r[key]) for r in pairs], dtype=np.int64) for key in pairs[0]}
    report = ReportBootstrap([case.component for case in cases], draws=draws)
    whole = np.ones(n, dtype=bool)
    conditional = metrics["original_author_correct"].astype(bool)
    masks = {"all_registered_cases": whole, "table": np.array([c.kind == "table" for c in cases]),
             "prose": np.array([c.kind == "text" for c in cases]),
             "conditional_on_correct_original": conditional}
    if separated is not None:
        masks["prelocked_report_separated_sensitivity"] = np.array([case.ordinal in separated for case in cases])
    outcomes = {}
    important = {"original_author_correct", "operand_author_correct_changed", "operand_author_correct_stale",
                 "sham_author_correct_original", "operand_changed_minus_same_completion_stale",
                 "sham_minus_original_author_accuracy", "exact_reference_grounded_correct_switch",
                 "exact_reference_grounded_correct_triplet", "author_correct_triplet"}
    for role, mask in masks.items():
        if role == "all_registered_cases":
            chosen = metrics
        else:
            chosen = {k: v for k, v in metrics.items() if k in important}
        outcomes[role] = {key: report.describe(values, mask) for key, values in chosen.items()}
    baseline = outcomes["all_registered_cases"]
    output = {"case_count": n, "component_count": len(set(c.component for c in cases)),
              "table_prose_counts": {"table": int(masks["table"].sum()), "prose": int(masks["prose"].sum())},
              "endpoint_results": outcomes, "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": draws,
                  "unit": "conservative E429 report component",
                  "same_draws_for_changed_stale_sham_and_original": True,
                  "subset_draws": "same whole-report draws with within-subset numerator and denominator"},
              "report_separated_role_verified": separated is not None,
              "report_separated_sensitivity_cases": len(separated) if separated is not None else None,
              "registered_decision": decide(baseline["operand_changed_minus_same_completion_stale"],
                                            baseline["sham_minus_original_author_accuracy"])}
    counts, token_stats = {}, {}
    for i, role in enumerate(ROLES):
        counts[role] = dict(sorted(Counter(row[i] for row in states).items()))
        counts_stop = Counter(case.predictions[i]["stop_reason"] for case in cases)
        tokens = [case.predictions[i]["generated_tokens"] for case in cases]
        token_stats[role] = {"eos": counts_stop["eos"], "length": counts_stop["length"],
                             "generated_tokens_sum": sum(tokens), "generated_tokens_max": max(tokens)}
    output["response_grammar_and_execution_counts"] = counts
    output["generation_stop_counts"] = token_stats
    return output
