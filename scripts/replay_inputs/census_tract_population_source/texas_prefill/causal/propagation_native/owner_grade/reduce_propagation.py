"""Independent owner reductions for the fixed Texas propagation assay."""

from collections import Counter
from statistics import fmean, median

import numpy as np


CHOICES = (362, 426, 356)
HOSTS = ("left", "right")
SITES = ("answer_prefix_colon", "last_menu_token")
TARGET, GENERIC, CONTROL = "target", "changed_nontarget", "equal_target_pair"
ARMS, CORNERS = (TARGET, GENERIC), ("00", "10", "01", "11")
PRIMARY = ("S_target_colon", "S_target_colon_minus_menu", "S_colon_target_minus_generic",
           "N_target_colon", "N_target_colon_minus_menu", "N_colon_target_minus_generic")
DRAWS, SEED, MIN_LOGITS = 20_000, 914039, .25
LABEL_ROLES = ("donor", "host", "third_choice")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indications(score, label):
    logits = score["choice_logits"]
    strict = logits[label] > max(value for i, value in enumerate(logits) if i != label)
    unrestricted = score["top1_token_id"] == CHOICES[label]
    return strict, unrestricted, strict and unrestricted


def winner(score):
    top = max(score["choice_logits"])
    winners = [i for i, value in enumerate(score["choice_logits"]) if value == top]
    return winners[0] if len(winners) == 1 else None


def signed(score, host, donor):
    logits = score["choice_logits"]
    return float(logits[donor])-float(logits[host])


def typed_corner(score, host, donor):
    menu = winner(score)
    top = score["top1_token_id"]
    remaining = ({0, 1, 2}-{host, donor}).pop()
    role = {host: "host", donor: "donor", remaining: "third_choice"}
    return {
        "host_exact": indications(score, host)[2], "donor_exact": indications(score, donor)[2],
        "strict_choice": role.get(menu, "tie"),
        "unrestricted_choice": role[CHOICES.index(top)] if top in CHOICES else "other_token",
    }


def directional(corners, host, donor, early_geometry, late_geometry):
    require(host != donor, "a donor-signed target edge must change its typed answer")
    response = {name: signed(corners[name], host, donor) for name in CORNERS}
    moves = {name: typed_corner(corners[name], host, donor) for name in CORNERS}
    suff = response["10"]-response["00"]
    nec = response["11"]-response["01"]
    return {
        "effects": {"S": suff, "N": nec, "full_early": response["11"]-response["00"],
                    "complement_only": response["01"]-response["00"], "interaction": nec-suff,
                    **{f"corner_{name}": value for name, value in response.items()}},
        "corners": moves,
        "norms": {"layer8_frobenius": early_geometry["frobenius"],
                  "layer16_singleton_frobenius": late_geometry["singleton"]["frobenius"],
                  "layer16_whole_state_frobenius": late_geometry["all_rows"]["frobenius"]},
        "C_role": "donor_C" if donor == 2 else "host_C" if host == 2 else "neither_C",
    }


def pair_indicators(directions):
    def flags(corner, goal):
        return all(moved["corners"][corner][goal] for moved in directions)

    host00 = flags("00", "host_exact")
    d11, d10 = (flags(name, "donor_exact") for name in ("11", "10"))
    e = host00 and d11
    return {"established": e, "preserve_from_stock": host00 and d10, "retain_established": e and d10,
            "restore_established": e and flags("01", "host_exact"),
            "disrupt_established": e and all(not row["corners"]["01"]["donor_exact"] for row in directions)}


def switch_counts(entries):
    totals = Counter()
    for directions in entries:
        totals.update(name for name, include in pair_indicators(directions).items() if include)
    overall = len(entries)
    established = totals["established"]

    def count(name, denominator):
        n = totals[name]
        return {"numerator": n, "denominator": denominator, "fraction": n/denominator if denominator else None}

    return {name: count(name, overall) for name in ("established", "preserve_from_stock", "retain_established",
                                                         "restore_established", "disrupt_established")} | {
        "conditional_on_established": {name: count(name, established) for name in ("retain_established", "restore_established",
                                                                                   "disrupt_established")},
    }


def distribution(values):
    return {"mean": fmean(values), "median": median(values), "minimum": min(values), "maximum": max(values),
            "exact_zero_count": sum(value == 0. for value in values), "forward_count": len(values)} if values else None


def signed_outcomes(entries):
    if not entries:
        return None
    effects = {key: fmean(row["effects"][key] for row in entries) for key in entries[0]["effects"]}
    norms = {key: distribution([row["norms"][key] for row in entries]) for key in entries[0]["norms"]}
    counts = {}
    for name in CORNERS:
        moved = [row["corners"][name] for row in entries]
        menu = Counter(x["strict_choice"] for x in moved)
        native = Counter(x["unrestricted_choice"] for x in moved)
        counts[name] = {"strict_choice": {k: menu[k] for k in (*LABEL_ROLES, "tie")},
                        "unrestricted_choice": {k: native[k] for k in (*LABEL_ROLES, "other_token")},
                        **{goal: sum(x[goal] for x in moved) for goal in ("host_exact", "donor_exact")}}
    return {"directional_views": len(entries), "mean_effects": effects, "physical_norms": norms, "corner_choices": counts,
            "switches": switch_counts([(entry,) for entry in entries])}


def pair_outcomes(pairs):
    require(bool(pairs), "unconditional pair reports require a complete roster")
    result = {"pairs": len(pairs), "switches": switch_counts(pairs),
              "directions": {name: signed_outcomes([pair[i] for pair in pairs]) for i, name in enumerate(HOSTS)}}
    result["mean_paired_effects"] = {key: fmean(fmean(row["effects"][key] for row in pair) for pair in pairs)
                                     for key in pairs[0][0]["effects"]}
    result["asymmetry"] = {}
    for measure in ("S", "N"):
        moves = [(pair[0]["effects"][measure] > 0., pair[1]["effects"][measure] > 0.) for pair in pairs]
        counts = Counter(moves)
        result["asymmetry"][f"positive_{measure}"] = {"both": counts[True, True], "left_only": counts[True, False],
                                                        "right_only": counts[False, True], "neither": counts[False, False]}
    result["asymmetry"]["exact_donor_by_corner"] = {}
    for corner in CORNERS:
        counts = Counter((a["corners"][corner]["donor_exact"], b["corners"][corner]["donor_exact"]) for a, b in pairs)
        result["asymmetry"]["exact_donor_by_corner"][corner] = {
            "both": counts[True, True], "left_only": counts[True, False], "right_only": counts[False, True],
            "neither": counts[False, False],
        }
    groups = ("donor_C", "host_C", "neither_C")
    result["option_C_role"] = {role: signed_outcomes([row for pair in pairs for row in pair if row["C_role"] == role])
                               for role in groups}
    return result


def projected_case(case, native, labels):
    stock = native["stock"]
    successes = [(identifier, indications(stock[identifier], labels[identifier][3])) for identifier in case.views]
    base = {key: sum(results[i] for _, results in successes) for i, key in enumerate(("strict", "unrestricted", "both"))}
    edges, controls = [], []
    for edge in case.edges:
        identifiers = (edge.left, edge.right)
        pair_labels = tuple(labels[identifier][3] for identifier in identifiers)
        require(all(labels[identifier][0] == case.id and labels[identifier][4] == case.target_row for identifier in identifiers)
                and labels[edge.left][2] == labels[edge.right][2], "paired typed source roles or menu order changed")
        admitted = native["edges"][edge.id]
        if edge.kind == "equal_target_swap":
            require(pair_labels[0] == pair_labels[1], "equal-target lane does not have one shared typed answer")
            controls.append((pair_labels[0], admitted))
            continue
        other = next(index for index in edge.changed if index != case.target_row)
        output = {}
        for arm in ARMS:
            output[arm] = {}
            for site in SITES:
                directions = []
                for i, host in enumerate(HOSTS):
                    native_arm = admitted[host][arm]
                    item = native_arm["sites"][site]
                    directions.append(directional(item["corners"], pair_labels[i], pair_labels[1-i],
                                                    native_arm["early_geometry"], item["late_geometry"]))
                output[arm][site] = tuple(directions)
        edges.append(("nontarget_before" if other < case.target_row else "nontarget_after", output))
    require(len(edges) == 36 and len(controls) == 18 and len(successes) == 36,
            "county did not retain all signed and equal-target rows")
    return {"position": case.target_row, "stock": base, "edges": edges, "controls": controls}


def primary_case(row):
    def lane(arm, site, metric):
        return fmean(fmean(direction["effects"][metric] for direction in result[arm][site])
                     for _, result in row["edges"])

    estimates = []
    for metric in ("S", "N"):
        sa = lane(TARGET, SITES[0], metric)
        estimates.extend((sa, sa-lane(TARGET, SITES[1], metric), sa-lane(GENERIC, SITES[0], metric)))
    return estimates


def primary_statistics(cases, bootstrap_seed=SEED, draws=DRAWS):
    require(len(cases) == 24 and len({pair[0] for pair in cases}) == 24, "primary requires 24 distinct full counties")
    positions = tuple(sorted((identifier, primary_case(case)) for identifier, case in cases if case["position"] == pos)
                      for pos in range(4))
    require(all(len(stratum) == 6 for stratum in positions), "primary needs all four complete printed row strata")
    values = np.asarray([[lane for _, lane in stratum] for stratum in positions], dtype=np.float64)
    require(values.shape == (4, 6, 6) and np.isfinite(values).all(), "invalid primary six-estimate matrix")
    points = values.mean(axis=(0, 1))
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed))
    resampled = np.stack([stratum[rng.integers(0, 6, size=(draws, 6))].mean(axis=1) for stratum in values], axis=1)
    critical = float(np.quantile(np.abs(resampled.mean(axis=1)-points).max(axis=1), .95, method="linear"))
    return {name: {"mean_native_logits": float(points[i]), "simultaneous_ci95": [float(points[i]-critical), float(points[i]+critical)],
                   "by_printed_row": {str(j+1): float(values[j, :, i].mean()) for j in range(4)}}
            for i, name in enumerate(PRIMARY)}


def equal_target_summary(controls):
    def describe(site, corner):
        rows = [(label, entry[host][CONTROL]["sites"][site]["corners"][corner])
                for label, entry in controls for host in HOSTS]
        margins = [score["choice_logits"][label]-max(value for i, value in enumerate(score["choice_logits"]) if i != label)
                   for label, score in rows]
        indicators = [indications(score, label) for label, score in rows]
        return {"mean_correct_vs_best_other_margin": fmean(margins), "directional_denominator": len(rows),
                "strict_directional_count": sum(x[0] for x in indicators),
                "unrestricted_directional_count": sum(x[1] for x in indicators),
                "joint_directional_count": sum(x[2] for x in indicators), "pair_denominator": len(controls),
                "joint_two_way_count": sum(a[2] and b[2] for a, b in zip(indicators[::2], indicators[1::2], strict=True)),
                "by_direction": {host: {"joint_correct_count": sum(x[2] for x in indicators[i::2]),
                                         "denominator": len(controls)} for i, host in enumerate(HOSTS)}}

    return {site: {corner: describe(site, corner) for corner in CORNERS} for site in SITES}


def arm_reports(edges):
    return {arm: {site: pair_outcomes([result[arm][site] for _, result in edges]) for site in SITES} for arm in ARMS}


def discrete_comparisons(arms, denominator):
    target, generic = arms[TARGET], arms[GENERIC]
    colon, menu = SITES
    outputs = {}
    for move in ("preserve_from_stock", "retain_established", "restore_established", "disrupt_established"):
        central = target[colon]["switches"][move]["numerator"]
        against_menu = central-target[menu]["switches"][move]["numerator"]
        against_generic = central-generic[colon]["switches"][move]["numerator"]
        outputs[move] = {"common_pair_denominator": denominator,
                         "target_colon_minus_target_menu_count": against_menu,
                         "target_colon_minus_generic_colon_count": against_generic,
                         "target_colon_minus_target_menu_fraction": against_menu/denominator,
                         "target_colon_minus_generic_colon_fraction": against_generic/denominator}
    return outputs


def stock_summary(cases):
    family_pass = sum(row["stock"]["both"] == 36 for row in cases)
    return {"counties": len(cases), "full_joint_counties": family_pass, "views": 36*len(cases),
            **{f"{key}_count": sum(row["stock"][key] for row in cases) for key in ("strict", "unrestricted", "both")}}


def summarize(cases, records, labels):
    summaries = [(case.id, projected_case(case, records[case.id], labels)) for case in cases]
    all_counties = [row for _, row in summaries]
    primary = primary_statistics(summaries)
    edges = [edge for row in all_counties for edge in row["edges"]]
    controls = [edge for row in all_counties for edge in row["controls"]]
    require(len(edges) == 864 and len(controls) == 432, "missing complete-county eligible evidence")
    all_arms = arm_reports(edges)
    require(all(block["option_C_role"][role]["directional_views"] == 576
                for arm in all_arms.values() for block in arm.values() for role in ("donor_C", "host_C", "neither_C")),
            "the complete menu permutation role counts changed")
    by_position = {}
    for i in range(4):
        position_rows = [row for row in all_counties if row["position"] == i]
        signed_edges = [edge for row in position_rows for edge in row["edges"]]
        arms = arm_reports(signed_edges)
        by_position[str(i+1)] = {"stock": stock_summary(position_rows), "signed_target_edges": arms,
                                 "common_denominator_switch_differences": discrete_comparisons(arms, len(signed_edges)),
                                 "equal_target_controls": equal_target_summary([edge for row in position_rows for edge in row["controls"]])}
    stock = stock_summary(all_counties)
    stock_pass = stock["full_joint_counties"] >= 20 and all(row["stock"]["full_joint_counties"] >= 4 for row in by_position.values())
    target, generic = (all_arms[arm][SITES[0]]["switches"]["established"]["numerator"] for arm in ARMS)
    early_pass = 10*target >= 3*864 and 10*(target-generic) >= 864
    baseline = stock_pass and early_pass
    decisions = {lane: baseline and all(primary[k]["mean_native_logits"] >= MIN_LOGITS
                                        and primary[k]["simultaneous_ci95"][0] > 0. for k in names)
                 for lane, names in (("sufficiency", PRIMARY[:3]), ("necessity", PRIMARY[3:]))}
    return {"counties": 24, "target_pairs": len(edges), "equal_target_pairs": len(controls), "eligible_pair_subset_used": False,
            "stock": stock, "primary": primary,
            "bootstrap": {"draws": DRAWS, "pcg64_seed": SEED, "family": list(PRIMARY)},
            "baseline": {"stock_pass": stock_pass, "early_literal_two_way_pass": early_pass,
                         "early_target_two_way_count": target, "early_generic_two_way_count": generic,
                         "early_denominator": len(edges), "all_pass": baseline},
            "decision": {**decisions, "descriptive_only": not baseline},
            "all_signed_target_edges": all_arms, "equal_target_controls": equal_target_summary(controls),
            "common_denominator_switch_differences": discrete_comparisons(all_arms, len(edges)),
            "by_printed_row": by_position,
            "by_changed_nontarget_order": {kind: arm_reports([edge for edge in edges if edge[0] == kind])
                                           for kind in ("nontarget_before", "nontarget_after")}}
