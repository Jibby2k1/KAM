"""Whole-county paired owner statistics for the frozen Texas A/P/B cube."""

from collections import Counter
from math import isclose
from statistics import fmean

import numpy as np

import reduce_propagation as propagation
from reduce_partition import DRAWS, SEED, PRACTICAL, count, require


STUDY = "kam-census-texas-cube-owner-grade-v1"
REGIONS = ("colon", "prompt", "bridge")
CORNERS = ("000", "001", "010", "011", "100", "101", "110", "111")
EFFECTS = ("j_ap_b0", "j_ab_p0", "j_pb_a0", "j_pb_a1", "k")
ADJUSTED = ("j_ap_b0", "j_ab_p0", "k")
PRIMARY = tuple(f"{key}_target" for key in EFFECTS) + tuple(f"{key}_target_minus_generic" for key in ADJUSTED)
DECISIONS = tuple(f"{key}_target" for key in ADJUSTED) + tuple(f"{key}_target_minus_generic" for key in ADJUSTED)


def effects(margins):
    f000, f001, f010, f011, f100, f101, f110, f111 = (margins[key] for key in CORNERS)
    ap = (f110-f100)-(f010-f000)
    ab = (f101-f100)-(f001-f000)
    pb0 = (f011-f010)-(f001-f000)
    pb1 = (f111-f110)-(f101-f100)
    return dict(zip(EFFECTS, (ap, ab, pb0, pb1, pb1-pb0), strict=True))


def direction(arm, older, host, donor):
    require(host != donor, "one signed edge no longer changes its typed answer")
    cube = arm["cube"]
    words = cube["corners"]
    corners = {key: propagation.typed_corner(words[key], host, donor) for key in CORNERS}
    margins = {key: propagation.signed(words[key], host, donor) for key in CORNERS}
    prior = older["sites"][propagation.SITES[0]]["corners"]
    established = propagation.indications(prior["00"], host)[2] and propagation.indications(prior["11"], donor)[2]
    return {"effects": effects(margins), "corners": corners, "margins": margins, "established": established,
            "geometry": {"layer8": arm["early_geometry"], **cube["late_geometry"]}}


def signed_county(case, current, earlier, labels):
    paired_edges = []
    for edge in case.edges:
        if edge.kind == "equal_target_swap":
            continue
        endpoints = (edge.left, edge.right)
        require(all(labels[view][0] == case.id and labels[view][4] == case.target_row for view in endpoints)
                and labels[edge.left][2] == labels[edge.right][2], "typed endpoints no longer share county, target row and menu")
        letters = [labels[view][3] for view in endpoints]
        now, old = current[edge.id], earlier[edge.id]
        paired_edges.append({arm: tuple(direction(now[host][arm], old[host][propagation.TARGET], letters[i], letters[1-i])
                                        for i, host in enumerate(propagation.HOSTS)) for arm in propagation.ARMS})
    require(len(paired_edges) == 36, "all 36 signed edges per county are required")
    return case.id, case.target_row, paired_edges


def county_estimands(edges, host=None):
    def mean_lane(arm, term):
        if host is None:
            return fmean(fmean(row["effects"][term] for row in edge[arm]) for edge in edges)
        return fmean(edge[arm][host]["effects"][term] for edge in edges)

    target = {term: mean_lane(propagation.TARGET, term) for term in EFFECTS}
    return (*target.values(), *(target[key]-mean_lane(propagation.GENERIC, key) for key in ADJUSTED))


def paired_intervals(counties):
    require(len(counties) == 24 and len({county[0] for county in counties}) == 24, "expected 24 distinct paired counties")
    strata = [sorted((key, edges) for key, row, edges in counties if row == position) for position in range(4)]
    require(all(len(group) == 6 for group in strata), "each printed-row stratum must contribute six complete counties")
    data = np.array([[county_estimands(edges) for _, edges in group] for group in strata], dtype=np.float64)
    directions = np.array([[county_estimands(edges, side) for _, _, edges in counties] for side in range(2)], dtype=np.float64)
    require(data.shape == (4, 6, len(PRIMARY)) and directions.shape == (2, 24, len(PRIMARY))
            and np.isfinite(data).all() and np.isfinite(directions).all(), "non-finite or incomplete signed estimates")
    mean = data.mean(axis=(0, 1))
    rng = np.random.Generator(np.random.PCG64(SEED))
    resampled = np.stack([row[rng.integers(0, 6, size=(DRAWS, 6))].mean(axis=1) for row in data], axis=1)
    critical = float(np.quantile(np.abs(resampled.mean(axis=1)-mean).max(axis=1), .95, method="linear"))
    return {key: {"mean_native_logits": float(mean[i]), "simultaneous_ci95": [float(mean[i]-critical), float(mean[i]+critical)],
                  "by_printed_row": {str(row+1): float(data[row, :, i].mean()) for row in range(4)},
                  "by_direction": {host: float(directions[side, :, i].mean()) for side, host in enumerate(propagation.HOSTS)}}
            for i, key in enumerate(PRIMARY)}


def classify(row):
    point = row["mean_native_logits"]
    lo, hi = row["simultaneous_ci95"]
    if point >= PRACTICAL and lo > 0.:
        return "material_positive"
    if point <= -PRACTICAL and hi < 0.:
        return "material_negative"
    if -PRACTICAL < lo <= hi < PRACTICAL:
        return "equivalent"
    return "unresolved"


def outcomes(pairs, corner):
    relevant = [(tuple(row["corners"][corner] for row in pair), all(row["established"] for row in pair)) for pair in pairs]
    earlier = [views for views, established in relevant if established]
    all_views = [views for views, _ in relevant]
    result = {}
    for label in ("host", "donor"):
        for suffix, views in (("", all_views), ("_on_prior_full_early_switches", earlier)):
            successes = sum(all(view[f"{label}_exact"] for view in branch) for branch in views)
            result[f"exact_{label}{suffix}"] = count(successes, len(views))
    for key, field, value in (("strict_tie", "strict_choice", "tie"), ("strict_third_choice", "strict_choice", "third_choice"),
                              ("unrestricted_third_choice", "unrestricted_choice", "third_choice"),
                              ("other_vocabulary_winner", "unrestricted_choice", "other_token")):
        result[f"with_any_{key}"] = count(sum(any(view[field] == value for view in branch) for branch in all_views), len(all_views))
    return result


def continuous(rows):
    return {"mean_corner_margins": {corner: fmean(row["margins"][corner] for row in rows) for corner in CORNERS},
            "mean_effects": {key: fmean(row["effects"][key] for row in rows) for key in EFFECTS},
            "geometry": {region: {measure: propagation.distribution([row["geometry"][region][measure] for row in rows])
                                   for measure in ("row_count", "changed_rows", "frobenius")}
                         for region in ("layer8", *REGIONS)}}


def directional_counts(rows):
    summarized = {}
    for corner in CORNERS:
        choices = [row["corners"][corner] for row in rows]
        entry = outcomes([(row,) for row in rows], corner)
        for name, field, other in (("menu_choice_counts", "strict_choice", "tie"),
                                   ("unrestricted_choice_counts", "unrestricted_choice", "other_token")):
            counts = Counter(row[field] for row in choices)
            entry[name] = {role: counts[role] for role in (*propagation.LABEL_ROLES, other)}
        summarized[corner] = entry
    return {**continuous(rows), "enrolled_directional_edges": len(rows), "choice_counts": summarized}


def lanes(edges):
    summary = {}
    for arm in propagation.ARMS:
        pairs = [edge[arm] for edge in edges]
        summary[arm] = {**continuous([row for pair in pairs for row in pair]), "enrolled_pairs": len(pairs),
                        "two_way_choice_counts": {corner: outcomes(pairs, corner) for corner in CORNERS},
                        "by_direction": {host: directional_counts([pair[i] for pair in pairs])
                                         for i, host in enumerate(propagation.HOSTS)}}
    return summary


def summarize(cases, current, older, labels, prior, partition):
    counties = [signed_county(case, current[case.id]["edges"], older[case.id]["edges"], labels) for case in cases]
    edges = [edge for _, _, rows in counties for edge in rows]
    require(len(edges) == 864, "the entire 864-pair signed cohort is required")
    primary = paired_intervals(counties)
    summary = lanes(edges)
    earlier = prior["all_signed_target_edges"][propagation.TARGET][propagation.SITES[0]]
    established = earlier["switches"]["established"]["numerator"]
    restoration = earlier["asymmetry"]["exact_donor_by_corner"]["01"]["both"]
    target = summary[propagation.TARGET]["two_way_choice_counts"]
    same_denominators = all(value[f"exact_{role}_on_prior_full_early_switches"]["denominator"] == established
                            for lane in summary.values() for value in lane["two_way_choice_counts"].values()
                            for role in ("host", "donor"))
    require(established == partition["prior_full_early_established_pairs"] == 518 and same_denominators
            and restoration == partition["prior_colon_restored_exact_donor_pairs"] == 241
            and target["000"]["exact_host"] == count(864, 864)
            and target["111"]["exact_donor_on_prior_full_early_switches"] == count(518, 518)
            and target["011"]["exact_donor"] == count(241, 864), "previous same-role switch counts changed")
    for arm in propagation.ARMS:
        old_pb = partition["all_edges"][arm]["mean_effects"]["interaction"]
        require(isclose(summary[arm]["mean_effects"]["j_pb_a0"], old_pb, rel_tol=0., abs_tol=1e-12),
                "recomputed prompt/bridge interaction with stock colon differs from the accepted partition")
    return {"scope": "repeated Texas propagation counties at the post-block-16 answer prefix", "region_order": list(REGIONS),
            "counties": 24, "target_pairs": len(edges), "row_subset_selected": False,
            "prior_full_early_established_pairs": established, "prior_colon_restored_exact_donor_pairs": restoration,
            "primary": primary, "decision": {key: classify(primary[key]) for key in DECISIONS},
            "bootstrap": {"draws": DRAWS, "pcg64_seed": SEED, "family": list(PRIMARY)}, "all_edges": summary,
            "by_printed_row": {str(i+1): lanes([edge for _, pos, rows in counties if pos == i for edge in rows]) for i in range(4)},
            "prior_equal_target_reference": prior["equal_target_controls"], "new_equal_target_pairs_scored": 0}
