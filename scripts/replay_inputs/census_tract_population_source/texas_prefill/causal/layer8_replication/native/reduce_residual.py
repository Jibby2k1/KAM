"""Pure owner statistics for the frozen independent Texas layer-8 intervention."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import math
from statistics import fmean
import struct

import numpy as np

from residual_core import HOSTS, LAYERS, MIN_COSINE, PRIMARY_LAYER, RELATIVE_DOSE, SITES
from wire_contract import VOCAB, exact, require


CHOICES = (362, 426, 356)
DRAWS, SEED = 20_000, 914027
POSITIONS = (0, 1, 2, 3)
STOCK_N, STRATUM_N, INTERSECTION_N = 20, 4, 18
MIN_LOGITS, MIN_SWITCH, MIN_SWITCH_ADVANTAGE = .25, .30, .10
DOSE_GRID = 2**18
GEOMETRY_FIELDS = ("row_count", "changed_rows", "frobenius", "radial_cosine",
                   "unchanged_outside_exact", "issued_words_exact")
PLAN_FIELDS = ("status", "numerator", "frobenius", "full_frobenius", "cosine_to_full_ray", "relative_error",
               "dose_pass", "angle_pass", "same_as_host", "fp32_endpoint_words_exact")


@dataclass(frozen=True, repr=False)
class VerifiedTape:
    cases: tuple = field(repr=False)
    records: dict = field(repr=False)
    forwards: int
    matched_pairs: int


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def count(value):
    return type(value) is int and value >= 0


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def result_score(score):
    require(exact(score, "choice_logits", "top1_token_id")
            and type(score["choice_logits"]) is list and len(score["choice_logits"]) == 3
            and count(score["top1_token_id"]) and score["top1_token_id"] < VOCAB, "unexpected blind cell score fields")
    logits, top = score["choice_logits"], score["top1_token_id"]
    for value in logits:
        require(type(value) is float and math.isfinite(value), "missing finite native logit")
        try:
            word = struct.pack("<f", value)
        except OverflowError as error:
            raise ValueError("native option logit overflows FP32") from error
        require(word[:2] == b"\x00\x00" and struct.unpack("<f", word)[0] == value,
                "native letter score failed exact BF16 promotion")
    if top in CHOICES:
        require(top == min(token for token, value in zip(CHOICES, logits, strict=True) if value == max(logits)),
                "native unrestricted score contradicts the exact tied menu")
    return logits, top


def validate_result(value, case, locations):
    require(exact(value, "score", "audit"), "unexpected response or audit fields at registered edit")
    result_score(value["score"])
    audit = value["audit"]
    width = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in locations)
    require(exact(audit, *GEOMETRY_FIELDS)
            and count(audit["row_count"]) and audit["row_count"] == width
            and count(audit["changed_rows"]) and audit["changed_rows"] <= width
            and finite(audit["frobenius"]) and audit["frobenius"] >= 0.
            and (audit["frobenius"] == 0. or audit["changed_rows"] > 0)
            and (audit["radial_cosine"] is None or finite(audit["radial_cosine"])
                 and -1 <= audit["radial_cosine"] <= 1 and audit["frobenius"] > 0.)
            and audit["unchanged_outside_exact"] is True and audit["issued_words_exact"] is True,
            "recorded native intervention did not preserve registered words")
    return audit["frobenius"]


def validate_matched(value, literal_norms, case, sites):
    require(exact(value, "eligible", "target_frobenius", "reason", "planned", "issued")
            and type(value["eligible"]) is bool, "matched physical roster is malformed")
    target = .5*min(radius for arms in literal_norms.values() for radius in arms.values())
    if target == 0.:
        require(value["eligible"] is False and value["issued"] is None and value["target_frobenius"] is None
                and value["reason"] == "zero_or_nonfinite_literal_dose"
                and exact(value["planned"], "literal_frobenius"), "zero literal ray was not kept as a geometry miss")
        declared = value["planned"]["literal_frobenius"]
        require(exact(declared, *HOSTS) and all(exact(declared[host], *SITES)
                    and all(finite(declared[host][site]) and close(declared[host][site], radius)
                            for site, radius in literal_norms[host].items()) for host in HOSTS),
                "zero-case literal dose did not replay")
        return False

    require(finite(value["target_frobenius"]) and close(value["target_frobenius"], target)
            and exact(value["planned"], *HOSTS), "matched radius differs from the fixed four-arm literal minimum")
    target = value["target_frobenius"]
    all_qualified = True
    for host, arms in value["planned"].items():
        require(exact(arms, *SITES), "matched plan omitted a candidate location")
        for site, plan in arms.items():
            require(exact(plan, *PLAN_FIELDS) and type(plan["status"]) is str, "incorrect native ray-planning metadata")
            for flag in ("dose_pass", "angle_pass", "same_as_host", "fp32_endpoint_words_exact"):
                require(plan[flag] is None or type(plan[flag]) is bool, "wrong represented gate type")
            for scalar in ("frobenius", "full_frobenius", "cosine_to_full_ray", "relative_error"):
                require(plan[scalar] is None or finite(plan[scalar]), "nonfinite planned physical scalar")
            full = plan["full_frobenius"]
            require(full is None or close(full, literal_norms[host][site]), "calibration full endpoint no longer equals literal dose")
            numeral, realized, cosine = (plan[key] for key in ("numerator", "frobenius", "cosine_to_full_ray"))
            if numeral is not None:
                require(count(numeral) and numeral <= DOSE_GRID and realized is not None and full is not None
                        and 0. <= realized <= full * (1.+1e-12) and plan["relative_error"] is not None
                        and close(plan["relative_error"], abs(realized-target)/target)
                        and plan["dose_pass"] is (realized > 0. and abs(realized-target) <= RELATIVE_DOSE*target)
                        and plan["angle_pass"] is (cosine is not None and cosine >= MIN_COSINE)
                        and (cosine is None or -1. <= cosine <= 1.)
                        and type(plan["same_as_host"]) is bool,
                        "represented physical dose gates do not reproduce independently")
            else:
                require(realized is None and plan["dose_pass"] is None and plan["angle_pass"] is None
                        and plan["relative_error"] is None and cosine is None, "missing ray still reports an issued dose")
            all_qualified &= (numeral is not None and numeral > 0 and plan["dose_pass"] is True
                              and plan["angle_pass"] is True and plan["same_as_host"] is False
                              and plan["fp32_endpoint_words_exact"] is True)
    radial_balance = all_qualified and all(
        abs(arms["target"]["frobenius"]-arms["changed_nontarget"]["frobenius"]) <= RELATIVE_DOSE*target
        for arms in value["planned"].values())
    eligible = bool(all_qualified and radial_balance)
    require(value["eligible"] is eligible, "whole four-arm eligibility changed after calibration")
    if not eligible:
        reason = "within_host_radial_mismatch" if all_qualified else "unrepresentable_common_radius_or_direction"
        require(value["issued"] is None and value["reason"] == reason, "ineligible ray acquired a behavioral observation")
        return False
    require(value["reason"] is None and exact(value["issued"], *HOSTS), "complete matched eligible cell lacks issued observations")
    for host, arms in value["issued"].items():
        require(exact(arms, *SITES), "eligible matched comparison omitted a site")
        for site, arm in arms.items():
            actual = validate_result(arm, case, sites[site])
            require(close(actual, value["planned"][host][site]["frobenius"]), "issued matched score dose differs from its plan")
    return True


def verify_tape(cases, records, supports):
    """Validate all blind scores, matching and received effects before orientation."""
    require(type(records) is list and len(records) == len(cases) == 24, "exact complete discovery roster required")
    matched = forwards = 0
    verified = {}
    for case, record in zip(cases, records, strict=True):
        require(exact(record, "id", "stock", "edges", "support", "forward_count")
                and record["id"] == case.id and record["support"] is (case.id in supports)
                and count(record["forward_count"]) and type(record["stock"]) is list and len(record["stock"]) == 36
                and type(record["edges"]) is list and len(record["edges"]) == 54, "blind case roster or canary scope changed")
        for identifier, item in zip(case.views, record["stock"], strict=True):
            require(exact(item, "id", "score") and item["id"] == identifier, "stock view order differs from the registered source")
            result_score(item["score"])
        case_matched = 0
        for edge, entry in zip(case.edges, record["edges"], strict=True):
            require(exact(entry, "id", "literal", "matched_8") and edge.id == entry["id"]
                    and exact(entry["literal"], *(str(depth) for depth in LAYERS)), "missing or reordered literal edge")
            target_changing = edge.kind == "target_swap"
            sites = ({"target": (case.target_row,), "changed_nontarget": tuple(i for i in edge.changed if i != case.target_row)}
                     if target_changing else {"combined_nontarget": edge.changed})
            depth_norms = {}
            for depth, pairs in entry["literal"].items():
                require(exact(pairs, *HOSTS), "literal edge omitted one donor direction")
                depth_norms[depth] = {}
                for host, arms in pairs.items():
                    require(exact(arms, *sites), "literal site or direction differs from the source pairing")
                    depth_norms[depth][host] = {site: validate_result(arm, case, sites[site]) for site, arm in arms.items()}
                require(all(close(depth_norms[depth]["left"][site], depth_norms[depth]["right"][site]) for site in sites),
                        "reverse literal transplant does not use the same two endpoints")
            if target_changing:
                case_matched += validate_matched(entry["matched_8"], depth_norms[str(PRIMARY_LAYER)], case, sites)
            else:
                require(entry["matched_8"] is None, "equal-target role was inappropriately dose-scored")
        expected_forwards = 36 + len(LAYERS)*(36*4+18*2) + 4*case_matched + (2*(1+len(LAYERS)) if case.id in supports else 0)
        require(record["forward_count"] == expected_forwards, "recorded native forward count differs from issued interventions")
        matched += case_matched
        forwards += expected_forwards
        verified[case.id] = record
    return VerifiedTape(tuple(cases), verified, forwards, matched)


def indicators(score, label):
    logits, top = score["choice_logits"], score["top1_token_id"]
    strict = logits[label] > max(value for i, value in enumerate(logits) if i != label)
    unrestricted = top == CHOICES[label]
    return strict, unrestricted, strict and unrestricted


def margin(score, right, left):
    logits = score["choice_logits"]
    return logits[right]-logits[left]


def min_margin(score, label):
    logits = score["choice_logits"]
    return logits[label] - max(value for i, value in enumerate(logits) if i != label)


def site_effect(arms, stock, labels, location):
    """Keep the same label basis on both hosts and all three native choices."""
    a, b = labels["left"], labels["right"]
    left_score = arms["left"][location]["score"]
    right_score = arms["right"][location]["score"]
    third = 3-a-b
    left_shift = margin(left_score, b, a)-margin(stock["left"], b, a)
    right_shift = margin(stock["right"], b, a)-margin(right_score, b, a)
    left_switch, right_switch = indicators(left_score, b), indicators(right_score, a)
    summary = {"left_shift": left_shift, "right_shift": right_shift, "symmetric": .5*(left_shift+right_shift),
               "interaction": right_shift-left_shift, "donor_worst_margin_left": min_margin(left_score, b),
               "donor_worst_margin_right": min_margin(right_score, a),
               "donor_vs_host_left": margin(left_score, b, a), "donor_vs_host_right": margin(right_score, a, b),
               "donor_vs_third_left": margin(left_score, b, third), "donor_vs_third_right": margin(right_score, a, third)}
    for i, name in enumerate(("strict", "unrestricted", "joint")):
        summary["left_"+name] = left_switch[i]
        summary["right_"+name] = right_switch[i]
        summary["both_"+name] = left_switch[i] and right_switch[i]
    return summary


def equal_effect(arms, stock, label):
    differences, retained = [], []
    foils = tuple(x for x in range(3) if x != label)
    foil_margins, foil_shifts = [[], []], [[], []]
    for host in HOSTS:
        edited = arms[host]["combined_nontarget"]["score"]
        original = stock[host]
        differences.append(min_margin(edited, label)-min_margin(original, label))
        retained.append(indicators(edited, label))
        for index, foil in enumerate(foils):
            foil_margins[index].append(margin(edited, label, foil))
            foil_shifts[index].append(margin(edited, label, foil)-margin(original, label, foil))
    return {"worst_margin_change": fmean(differences),
            "foil_1_margin": fmean(foil_margins[0]), "foil_2_margin": fmean(foil_margins[1]),
            "foil_1_change": fmean(foil_shifts[0]), "foil_2_change": fmean(foil_shifts[1]),
            "both_strict": retained[0][0] and retained[1][0],
            "both_unrestricted": retained[0][1] and retained[1][1],
            "both_joint": retained[0][2] and retained[1][2]}


@dataclass
class County:
    position: int
    stock: tuple
    match_trials: tuple
    literal: dict = field(default_factory=lambda: defaultdict(list))
    equal: dict = field(default_factory=lambda: defaultdict(list))
    matched: list = field(default_factory=list)
    doses: list = field(default_factory=list)
    physical: dict = field(default_factory=lambda: defaultdict(list))
    rejection: Counter = field(default_factory=Counter)

    @property
    def stock_complete(self):
        return all(item[2] for item in self.stock)

    @property
    def geometry_complete(self):
        return all(self.match_trials)

    @property
    def paired(self):
        return self.stock_complete and self.geometry_complete


def owner_statistics(verified, labels):
    counties = []
    for case in verified.cases:
        record = verified.records[case.id]
        score = {item["id"]: item["score"] for item in record["stock"]}
        stock = tuple(indicators(value, labels[identity][3]) for identity, value in score.items())
        trials = tuple(item["matched_8"]["eligible"] for item in record["edges"] if item["matched_8"] is not None)
        county = County(case.target_row, stock, trials)
        require(len(county.match_trials) == 36, "the exact within-county pair denominator changed")
        for edge, item in zip(case.edges, record["edges"], strict=True):
            given = dict(zip(HOSTS, (edge.left, edge.right), strict=True))
            stocks = {host: score[identifier] for host, identifier in given.items()}
            own = {host: labels[identifier][3] for host, identifier in given.items()}
            require((own["left"] != own["right"]) is (edge.kind == "target_swap")
                    and labels[edge.left][0] == labels[edge.right][0] == case.id
                    and labels[edge.left][2] == labels[edge.right][2], "owner answer and native pair geometry differ")
            qualified = all(indicators(stocks[host], own[host])[2] for host in HOSTS)
            for depth, arms in item["literal"].items():
                for host in HOSTS:
                    for site, arm in arms[host].items():
                        county.physical[depth, site].append(arm["audit"])
            matched = item["matched_8"]
            if matched is not None and not matched["eligible"]:
                county.rejection[matched["reason"]] += 1
            if not qualified:
                continue
            if edge.kind == "equal_target_swap":
                for depth, arms in item["literal"].items():
                    county.equal[depth].append(equal_effect(arms, stocks, own["left"]))
                continue
            partner = next(i for i in edge.changed if i != case.target_row)
            order = "nontarget_before" if partner < case.target_row else "nontarget_after"
            for depth, arms in item["literal"].items():
                trial = {site: site_effect(arms, stocks, own, site) for site in SITES}
                county.literal[depth].append(trial | {"order": order})
            lane = item["matched_8"]
            if lane["eligible"]:
                county.matched.append({site: site_effect(lane["issued"], stocks, own, site) for site in SITES} | {"order": order})
                county.doses.append(lane["target_frobenius"])
        counties.append(county)
    return counties


def stratified_draws(positions):
    rng = np.random.Generator(np.random.PCG64(SEED))
    where = [np.flatnonzero(np.asarray(positions) == pos) for pos in POSITIONS]
    if any(x.size == 0 for x in where):
        return None
    picks = [ids[rng.integers(0, len(ids), (DRAWS, len(ids)))] for ids in where]
    return where, picks


def stratified_means(county_values, plan):
    values = np.asarray(county_values, dtype=np.float64)
    where, picks = plan
    point_positions = np.stack([values[ids].mean(axis=0) for ids in where])
    draw_means = np.stack([values[samples].mean(axis=1) for samples in picks]).mean(axis=0)
    return point_positions.mean(axis=0), point_positions, draw_means


def effect_summary(county_values, plan, names, *, simultaneous=False):
    point, rows, draws = stratified_means(county_values, plan)
    if simultaneous:
        radius = float(np.quantile(np.max(np.abs(draws-point), axis=1), .95))
        intervals = np.stack((point-radius, point+radius), axis=1)
    else:
        intervals = np.quantile(draws, (.025, .975), axis=0).T
    label = "simultaneous_95_interval" if simultaneous else "pointwise_95_interval"
    return {name: {"estimate": float(point[i]), label: intervals[i].tolist(),
                   "by_target_row": rows[:, i].tolist()} for i, name in enumerate(names)}


def numeric_summary(rows):
    data = tuple(rows)
    if not data:
        return None
    return {"n": len(data), "mean": fmean(data), "min": min(data), "max": max(data)}


def phase_match(counties):
    if not counties:
        return None
    plan = stratified_draws([county.position for county in counties])
    if plan is None:
        return None
    require(all(len(county.matched) == 36 and len(county.literal[str(PRIMARY_LAYER)]) == 36 for county in counties),
            "matched primary requires all frozen target-changing edges per intersected county")
    pair_values, literal = [], []
    literal_hits = [Counter() for _ in POSITIONS]
    for county in counties:
        trials = county.matched
        targeted = fmean(row["target"]["symmetric"] for row in trials)
        control = fmean(row["changed_nontarget"]["symmetric"] for row in trials)
        pair_values.append((targeted, targeted-control))
        a, b = [fmean(row[site]["both_joint"] for row in county.literal[str(PRIMARY_LAYER)]) for site in SITES]
        literal.append((a, b, a-b))
        by_position = literal_hits[county.position]
        by_position["pairs"] += 36
        for site in SITES:
            by_position[site] += sum(row[site]["both_joint"] for row in county.literal[str(PRIMARY_LAYER)])
    return {
        "matched": effect_summary(pair_values, plan, ("matched_target", "matched_target_minus_changed_nontarget"),
                                  simultaneous=True),
        "matched_directions": directional_summary(counties, matched=True),
        "literal_switch": effect_summary(literal, plan, ("target", "changed_nontarget", "target_minus_changed_nontarget")),
        "literal_pairs": len(counties)*36,
        "literal_joint_switched_pairs": {site: sum(position[site] for position in literal_hits) for site in SITES},
        "literal_joint_switched_by_target_row": [dict(c) for c in literal_hits],
        "matched_shared_radius": numeric_summary(radius for county in counties for radius in county.doses),
    }


def directional_summary(counties, *, matched=False, depth=None):
    """Describe both opaque directions on eligible edges, retaining row-order sensitivity."""
    blocks = [county.matched if matched else county.literal.get(depth, ()) for county in counties]
    fields = ("left_shift", "right_shift", "symmetric", "interaction", "donor_worst_margin_left", "donor_worst_margin_right",
              "donor_vs_host_left", "donor_vs_host_right", "donor_vs_third_left", "donor_vs_third_right")
    decision_fields = tuple(prefix+"_"+name for prefix in ("left", "right", "both") for name in ("strict", "unrestricted", "joint"))
    result = {}
    for group in ("all", "nontarget_before", "nontarget_after"):
        groups = [[trial for trial in block if group == "all" or trial["order"] == group] for block in blocks]
        selected = [part for part in groups if part]
        result[group] = {"eligible_pairs": sum(map(len, selected)), "eligible_counties": len(selected), "sites": {}}
        for site in SITES:
            result[group]["sites"][site] = {
                "county_macro_margin_statistics": {
                    key: numeric_summary(fmean(row[site][key] for row in block) for block in selected) for key in fields},
                "pair_or_direction_hit_counts": {key: sum(row[site][key] for block in selected for row in block)
                                                 for key in decision_fields},
            }
    return result


def literal_complete_stock(counties):
    complete = [county for county in counties if county.stock_complete]
    plan = stratified_draws([county.position for county in complete])
    if plan is None:
        return None
    out = {}
    for depth in LAYERS:
        samples = []
        for county in complete:
            rows = county.literal[str(depth)]
            require(len(rows) == 36, "complete stock county lost its literal grid")
            target, comparator = (fmean(row[site]["symmetric"] for row in rows) for site in SITES)
            tight, soft = (fmean(row[site]["both_joint"] for row in rows) for site in SITES)
            samples.append((target, comparator, target-comparator, tight, soft, tight-soft))
        out[str(depth)] = effect_summary(
            samples, plan, ("target_logit", "changed_nontarget_logit", "target_minus_changed_nontarget_logit",
                            "target_bidirectional_joint", "changed_nontarget_bidirectional_joint",
                            "target_minus_changed_nontarget_bidirectional_joint"))
    return out


def physical_summary(counties):
    flattened = defaultdict(list)
    for county in counties:
        for cell, audits in county.physical.items():
            flattened[cell].extend(audits)
    return {layer: {
        site: {"issued_edits": len(rays),
               "frobenius": numeric_summary(x["frobenius"] for x in rays),
               "changed_words_row_count": numeric_summary(x["changed_rows"] for x in rays),
               "radial_cosine": numeric_summary(x["radial_cosine"] for x in rays if x["radial_cosine"] is not None)}
        for (depth, site), rays in flattened.items() if depth == layer}
        for layer in map(str, LAYERS)}


def phase_equal(counties):
    output = {}
    for depth in LAYERS:
        blocks = [county.equal.get(str(depth), ()) for county in counties]
        keep = [part for part in blocks if part]
        output[str(depth)] = {"eligible_pairs": sum(map(len, keep)), "eligible_counties": len(keep),
                              "county_macro_margin_statistics": {
                                  key: numeric_summary(fmean(x[key] for x in part) for part in keep)
                                  for key in ("worst_margin_change", "foil_1_margin", "foil_2_margin",
                                              "foil_1_change", "foil_2_change")},
                              "both_retained": {key: sum(x[key] for part in keep for x in part)
                                                for key in ("both_strict", "both_unrestricted", "both_joint")}}
    return output


def counts_by_position(counties, indicator):
    selected = [county for county in counties if indicator(county)]
    return {"complete_counties": len(selected),
            "by_target_row": [sum(row.position == p for row in selected) for p in POSITIONS],
            "all_counties": len(counties), "all_by_target_row": [6]*4}


def summarize(verified, labels):
    counties = owner_statistics(verified, labels)
    stock = counts_by_position(counties, lambda c: c.stock_complete)
    geometry = counts_by_position(counties, lambda c: c.geometry_complete)
    common = counts_by_position(counties, lambda c: c.paired)
    stock["joint_views"] = sum(i[2] for county in counties for i in county.stock)
    stock["strict_views"] = sum(i[0] for county in counties for i in county.stock)
    stock["unrestricted_views"] = sum(i[1] for county in counties for i in county.stock)
    for name, idx in (("joint_views", 2), ("strict_views", 0), ("unrestricted_views", 1)):
        stock[name+"_by_target_row"] = [sum(row[idx] for c in counties if c.position == p for row in c.stock) for p in POSITIONS]
    stock["views"], stock["views_by_target_row"] = 864, [216]*4
    geometry["matched_target_changing_pairs"] = verified.matched_pairs
    geometry["matched_pairs_by_target_row"] = [
        sum(sum(c.match_trials) for c in counties if c.position == p) for p in POSITIONS]
    geometry["all_target_changing_pairs"] = 864
    geometry["rejection_counts"] = dict(sum((c.rejection for c in counties), Counter()))
    stock_pass = stock["complete_counties"] >= STOCK_N and min(stock["by_target_row"]) >= STRATUM_N
    common_pass = common["complete_counties"] >= INTERSECTION_N and min(common["by_target_row"]) >= STRATUM_N
    primary = phase_match([county for county in counties if county.paired])
    matched_pass = literal_pass = None
    if primary is not None:
        paired = primary["matched"]["matched_target_minus_changed_nontarget"]
        by_row = primary["literal_joint_switched_by_target_row"]
        target_rate, control_rate = [
            sum(Fraction(row[site], row["pairs"]) for row in by_row)/4 for site in SITES]
        matched_pass = (paired["estimate"] >= MIN_LOGITS and paired["simultaneous_95_interval"][0] > 0.
                        and min(paired["by_target_row"]) > 0.)
        literal_pass = (target_rate >= Fraction(str(MIN_SWITCH))
                        and target_rate-control_rate >= Fraction(str(MIN_SWITCH_ADVANTAGE)))
    passed = stock_pass and common_pass and matched_pass is True and literal_pass is True
    return {"stock": stock, "geometry": geometry, "intersection": common,
            "primary_intersection": primary,
            "literal_all_stock_joint_eligible_pairs": {str(depth): directional_summary(counties, depth=str(depth))
                                                       for depth in LAYERS},
            "literal_complete_stock_county_pointwise": literal_complete_stock(counties),
            "equal_target_all_stock_joint_eligible_pairs": phase_equal(counties),
            "literal_physical_audit_all_issued": physical_summary(counties),
            "decision": {"full_stock_pass": stock_pass, "complete_intersection_pass": common_pass,
                         "matched_effect_gate": matched_pass if stock_pass and common_pass else None,
                         "literal_bidirectional_gate": literal_pass if stock_pass and common_pass else None,
                         "independent_layer8_replication_passed": passed,
                         "confirmation_authorized": False},
            "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole county", "strata": "printed target row",
                          "strata_weight": "equal", "intervals": "matched two-member max-centered absolute, literal pointwise"},
            "thresholds": {"complete_stock_counties": STOCK_N, "minimum_per_position": STRATUM_N,
                           "complete_common_counties": INTERSECTION_N, "matched_primary_native_logits": MIN_LOGITS,
                           "literal_bidirectional_joint_rate": MIN_SWITCH,
                           "literal_target_minus_control_rate": MIN_SWITCH_ADVANTAGE}}
