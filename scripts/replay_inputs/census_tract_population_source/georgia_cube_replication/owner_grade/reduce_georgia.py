"""Compute the registered Georgia decisions from authenticated native outcomes."""

from collections import Counter

import reduce_cube as texas
import reduce_propagation as reader

require = texas.require


def signed_direction(arm, host, donor):
    require(host != donor, "target swap must change the typed option")
    cube = arm["cube"]
    corners = {key: reader.typed_corner(cube["corners"][key], host, donor) for key in texas.CORNERS}
    margins = {key: reader.signed(cube["corners"][key], host, donor) for key in texas.CORNERS}
    return {"effects": texas.effects(margins), "corners": corners, "margins": margins,
            "stock_to_donor": corners["000"]["host_exact"] and corners["111"]["donor_exact"],
            "geometry": {"layer8": arm["early_geometry"], **cube["late_geometry"]}}


def project_county(case, record, labels):
    stock = Counter()
    for view, score in record["stock"].items():
        strict, unrestricted, both = reader.indications(score, labels[view][3])
        stock.update({"strict": strict, "unrestricted": unrestricted, "both": both})
    edges = []
    for edge in case.edges:
        if edge.kind != "target_swap":
            continue
        left, right = (labels[view] for view in (edge.left, edge.right))
        require(left[0] == right[0] == case.id and left[4] == right[4] == case.target_row
                and left[2] == right[2], "typed pair left its case, query row or menu")
        options = (left[3], right[3])
        directions = record["edges"][edge.id]
        edges.append({arm: tuple(signed_direction(directions[side][arm], options[i], options[1-i])
                                 for i, side in enumerate(reader.HOSTS)) for arm in reader.ARMS})
    require(len(edges) == len(record["stock"]) == 36, "all registered views and target pairs are required")
    return edges, {"stock": dict(stock)}


def directional_counts(directions):
    choices = {}
    for corner in texas.CORNERS:
        views = [direction["corners"][corner] for direction in directions]
        fields = {}
        for field, levels in (("strict_choice", (*reader.LABEL_ROLES, "tie")),
                              ("unrestricted_choice", (*reader.LABEL_ROLES, "other_token"))):
            counts = Counter(view[field] for view in views)
            fields[field] = {level: counts[level] for level in levels}
        choices[corner] = fields
    return {**texas.continuous(directions), "choice_counts": choices}


def outcomes(edges):
    summary = {}
    for arm in reader.ARMS:
        pairs = [edge[arm] for edge in edges]
        by_corner = {}
        for corner in texas.CORNERS:
            views = [tuple(row["corners"][corner] for row in pair) for pair in pairs]
            by_corner[corner] = {
                label: texas.count(sum(all(row[f"{label}_exact"] for row in pair) for pair in views), len(views))
                for label in ("host", "donor")
            }
        summary[arm] = {**texas.continuous([row for pair in pairs for row in pair]),
                        "both_directions": by_corner,
                        "joint_stock_to_donor": texas.count(
                            sum(all(row["stock_to_donor"] for row in pair) for pair in pairs), len(pairs)),
                        "by_direction": {side: directional_counts([pair[i] for pair in pairs])
                                         for i, side in enumerate(reader.HOSTS)}}
    return summary


def decisions(primary, competence):
    tests = (
        ("negative_target_specific_three_way_interaction",
         {"k_target": "material_negative", "k_target_minus_generic": "material_negative"}),
        ("conditional_prompt_bridge_sign_reversal",
         {"j_pb_a0_target": "material_positive", "j_pb_a1_target": "material_negative"}),
    )
    classification = {key: texas.classify(value) for key, value in primary.items()}
    combined = {}
    for name, required in tests:
        opposite = {key: "material_negative" if direction == "material_positive"
                    else "material_positive" for key, direction in required.items()}
        if not competence:
            combined[name] = "descriptive_competence_gate_missed"
        elif all(classification[key] == value for key, value in required.items()):
            combined[name] = "replicated"
        elif all(classification[key] == value for key, value in opposite.items()):
            combined[name] = "opposite_direction"
        elif all(classification[key] == "equivalent" for key in required):
            combined[name] = "equivalent"
        else:
            combined[name] = "unresolved"
    return {"joint": combined, "by_contrast": classification}


def summarize(cases, records, labels):
    require(len(cases) == 24 and {case.id for case in cases} == records.keys()
            and set().union(*(case.views.keys() for case in cases)) == labels.keys(),
            "the complete frozen cohort and all typed views are required")
    counties, stocks = [], {}
    for case in cases:
        edges, stock = project_county(case, records[case.id], labels)
        counties.append((case.id, case.target_row, edges))
        stocks[case.id] = stock
    primary = texas.paired_intervals(counties)
    edges = [edge for _, _, pairs in counties for edge in pairs]
    require(len(edges) == 864, "the complete 864-edge denominator is required")
    stock = reader.stock_summary(list(stocks.values()))
    by_position = {}
    for row in range(4):
        group = [(key, pairs) for key, position, pairs in counties if row == position]
        by_position[str(row+1)] = {"stock": reader.stock_summary([stocks[key] for key, _ in group]),
                                  "edges": outcomes([edge for _, pairs in group for edge in pairs])}
    stock_pass = stock["full_joint_counties"] >= 20 and all(
        sub["stock"]["full_joint_counties"] >= 4 for sub in by_position.values())
    pooled = outcomes(edges)
    target, generic = (pooled[arm]["joint_stock_to_donor"]["numerator"] for arm in reader.ARMS)
    early_pass = 10*target >= 3*len(edges) and 10*(target-generic) >= len(edges)
    return {"counties": len(counties), "target_pairs": len(edges), "new_equal_target_pairs_scored": 0,
            "region_order": list(texas.REGIONS), "stock": stock, "all_edges": pooled, "by_printed_row": by_position,
            "competence": {"stock_pass": stock_pass, "early_target_over_generic_pass": early_pass,
                           "passed": stock_pass and early_pass},
            "primary": primary, "decision": decisions(primary, stock_pass and early_pass),
            "bootstrap": {"draws": texas.DRAWS, "pcg64_seed": texas.SEED, "family": list(texas.PRIMARY)}}
