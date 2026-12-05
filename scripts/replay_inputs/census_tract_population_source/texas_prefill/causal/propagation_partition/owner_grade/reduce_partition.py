"""Paired owner statistics for the frozen Texas prompt/bridge partition."""

from collections import Counter
from statistics import fmean

import numpy as np

import reduce_propagation as prior


STUDY = "kam-census-texas-partition-owner-grade-v1"
PREFIX, BRIDGE = "prompt", "bridge"
REGIONS = (PREFIX, BRIDGE)
PRIMARY = ("p_target", "b_target", "p_conditional_target", "b_conditional_target", "interaction_target",
           "p_target_minus_generic", "b_target_minus_generic", "interaction_target_minus_generic")
DRAWS, SEED, PRACTICAL = 20_000, 914039, .25
require = prior.require


def direction(record, reference, host_label, donor_label):
    require(host_label != donor_label, "the registered partition uses target-changing edges")
    current = record["partition"]
    earlier = reference["sites"][prior.SITES[0]]["corners"]
    corners = {name: prior.typed_corner(current["corners"][name], host_label, donor_label) for name in prior.CORNERS}
    margins = {name: prior.signed(current["corners"][name], host_label, donor_label) for name in prior.CORNERS}
    y00, y10, y01, y11 = (margins[name] for name in prior.CORNERS)
    p, b, p_cond, b_cond = y10-y00, y01-y00, y11-y01, y11-y10
    return {
        "effects": {"p": p, "b": b, "p_conditional": p_cond, "b_conditional": b_cond,
                    "interaction": p_cond-p, "whole_complement": y11-y00},
        "margins": margins,
        "corners": corners,
        "earlier_established": prior.indications(earlier["00"], host_label)[2]
        and prior.indications(earlier["11"], donor_label)[2],
        "earlier_colon_restored_donor": prior.indications(earlier["01"], donor_label)[2],
        "geometry": {"layer8": record["early_geometry"], **current["late_geometry"]},
    }


def county(case, current, earlier, labels):
    edges = []
    for edge in case.edges:
        if edge.kind == "equal_target_swap":
            continue
        identifiers = (edge.left, edge.right)
        require(all(labels[identifier][0] == case.id and labels[identifier][4] == case.target_row for identifier in identifiers)
                and labels[edge.left][2] == labels[edge.right][2], "the exact prior typed endpoint mapping changed")
        letters = [labels[view][3] for view in identifiers]
        current_hosts, earlier_hosts = current[edge.id], earlier[edge.id]
        edges.append({arm: tuple(direction(current_hosts[host][arm], earlier_hosts[host][prior.TARGET], letters[i], letters[1-i])
                                 for i, host in enumerate(prior.HOSTS)) for arm in prior.ARMS})
    require(len(edges) == 36, "every county must retain all 36 fixed target-changing edges")
    return case.target_row, edges


def primary_county(edges):
    def effects(arm, name):
        return fmean(fmean(record["effects"][name] for record in edge[arm]) for edge in edges)

    metrics = ("p", "b", "p_conditional", "b_conditional", "interaction")
    target = [effects(prior.TARGET, metric) for metric in metrics]
    return (*target, *(target[i]-effects(prior.GENERIC, metrics[i]) for i in (0, 1, 4)))


def paired_intervals(counties):
    require(len(counties) == 24 and len({case[0] for case in counties}) == 24, "the full registered 24 counties must be graded")
    strata = [sorted((key, primary_county(records)) for key, position, records in counties if position == row) for row in range(4)]
    require(all(len(stratum) == 6 for stratum in strata), "printed-row strata need exactly six counties each")
    data = np.array([[value for _, value in stratum] for stratum in strata], dtype=np.float64)
    require(data.shape == (4, 6, len(PRIMARY)) and np.isfinite(data).all(), "invalid eight-estimate primary matrix")
    mean = data.mean(axis=(0, 1))
    rng = np.random.Generator(np.random.PCG64(SEED))
    resampled = np.stack([stratum[rng.integers(0, 6, size=(DRAWS, 6))].mean(axis=1) for stratum in data], axis=1)
    critical = float(np.quantile(np.abs(resampled.mean(axis=1)-mean).max(axis=1), .95, method="linear"))
    return {name: {"mean_native_logits": float(mean[i]), "simultaneous_ci95": [float(mean[i]-critical), float(mean[i]+critical)],
                   "by_printed_row": {str(row+1): float(data[row, :, i].mean()) for row in range(4)}}
            for i, name in enumerate(PRIMARY)}


def decisions(summary):
    def positive(name):
        row = summary[name]
        return row["mean_native_logits"] >= PRACTICAL and row["simultaneous_ci95"][0] > 0.

    def equivalent(name):
        a, b = summary[name]["simultaneous_ci95"]
        return -PRACTICAL < a <= b < PRACTICAL

    interaction = summary["interaction_target"]
    direction = "positive" if positive("interaction_target") else (
        "negative" if interaction["mean_native_logits"] <= -PRACTICAL and interaction["simultaneous_ci95"][1] < 0. else "unresolved")
    return {
        "prompt_stock_context_supported": positive("p_target") and positive("p_target_minus_generic"),
        "bridge_stock_context_supported": positive("b_target") and positive("b_target_minus_generic"),
        "prompt_alone_equivalent_to_full_complement": equivalent("b_conditional_target"),
        "bridge_alone_equivalent_to_full_complement": equivalent("p_conditional_target"),
        "interaction_target": direction,
    }


def count(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "fraction": numerator/denominator if denominator else None}


def movement(rows, corners):
    totals = Counter()
    for pair in rows:
        established = all(row["earlier_established"] for row in pair)
        prior_restored = all(row["earlier_colon_restored_donor"] for row in pair)
        host = all(row["corners"][corners]["host_exact"] for row in pair)
        donor = all(row["corners"][corners]["donor_exact"] for row in pair)
        totals.update(x for x, passed in (("host", host), ("donor", donor), ("established", established),
                                          ("prior_restored", prior_restored), ("established_donor", established and donor),
                                          ("reproduce_prior_restored", prior_restored and donor)) if passed)
    return {"exact_host": count(totals["host"], len(rows)), "exact_donor": count(totals["donor"], len(rows)),
            "donor_on_prior_full_early_switches": count(totals["established_donor"], totals["established"]),
            "reproduce_prior_colon_restored_donor": count(totals["reproduce_prior_restored"], totals["prior_restored"]),
            "reproduce_prior_colon_restored_donor_all_enrolled": count(totals["reproduce_prior_restored"], len(rows))}


def measures(rows):
    return {"mean_effects": {key: fmean(item["effects"][key] for item in rows) for key in rows[0]["effects"]},
            "mean_corner_margins": {corner: fmean(item["margins"][corner] for item in rows) for corner in prior.CORNERS},
            "geometry": {region: {"norm_frobenius": prior.distribution([item["geometry"][region]["frobenius"] for item in rows]),
                                  "changed_token_rows": prior.distribution([item["geometry"][region]["changed_rows"] for item in rows]),
                                  "available_token_rows": prior.distribution([item["geometry"][region]["row_count"] for item in rows])}
                         for region in ("layer8", *REGIONS)}}


def by_direction(rows):
    movement_by_corner = {}
    for name in prior.CORNERS:
        corners = [row["corners"][name] for row in rows]
        strict = Counter(item["strict_choice"] for item in corners)
        native = Counter(item["unrestricted_choice"] for item in corners)
        movement_by_corner[name] = {**movement([(item,) for item in rows], name),
                                    "strict_choice_counts": {key: strict[key] for key in (*prior.LABEL_ROLES, "tie")},
                                    "unrestricted_choice_counts": {key: native[key] for key in (*prior.LABEL_ROLES, "other_token")}}
    return {**measures(rows), "enrolled_directional_edges": len(rows), "choice_counts": movement_by_corner}


def arm_summary(edges):
    result = {}
    for arm in prior.ARMS:
        paired = [edge[arm] for edge in edges]
        whole = [row for pair in paired for row in pair]
        result[arm] = {
            **measures(whole), "enrolled_pairs": len(paired),
            "two_way_choice_counts": {corner: movement(paired, corner) for corner in prior.CORNERS},
            "by_direction": {host: by_direction([term[i] for term in paired]) for i, host in enumerate(prior.HOSTS)},
        }
    return result


def summarize(cases, current, earlier, labels, prior_analysis):
    counties = [(case.id, *county(case, current[case.id]["edges"], earlier[case.id]["edges"], labels)) for case in cases]
    choices = [edge for _, _, rows in counties for edge in rows]
    require(len(choices) == 864, "the primary and behavior denominator is the complete 864 edges")
    primary = paired_intervals(counties)
    arms = arm_summary(choices)
    target = arms[prior.TARGET]["two_way_choice_counts"]
    previous = prior_analysis["all_signed_target_edges"][prior.TARGET][prior.SITES[0]]
    established = previous["switches"]["established"]["numerator"]
    restoration = previous["asymmetry"]["exact_donor_by_corner"]["01"]["both"]
    shared_denominators = all(
        corner["donor_on_prior_full_early_switches"]["denominator"] == established
        and corner["reproduce_prior_colon_restored_donor"]["denominator"] == restoration
        for arm in arms.values() for corner in arm["two_way_choice_counts"].values()
    )
    require(established == 518 and restoration == 241 and shared_denominators
            and target["11"]["exact_donor"] == count(restoration, 864)
            and target["11"]["reproduce_prior_colon_restored_donor"] == count(restoration, restoration),
            "the previously published exact full-early or colon-restored denominators changed")
    return {"scope": "repeated Texas propagation counties, colon held at stock", "counties": 24, "target_pairs": 864,
            "prior_full_early_established_pairs": established, "prior_colon_restored_exact_donor_pairs": restoration,
            "row_subset_selected": False, "primary": primary, "decision": decisions(primary),
            "bootstrap": {"draws": DRAWS, "pcg64_seed": SEED, "family": list(PRIMARY)}, "all_edges": arms,
            "by_printed_row": {str(i+1): arm_summary([edge for _, pos, rows in counties if pos == i for edge in rows]) for i in range(4)},
            "prior_equal_target_reference": prior_analysis["equal_target_controls"], "new_equal_target_pairs_scored": 0}
