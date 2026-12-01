#!/usr/bin/env python3
"""Certify the source-disjoint capacity of the frozen archive-qualified train roster."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import NamedTuple


BASE = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Option(NamedTuple):
    row: int
    family: int
    host_component: int
    page_a: str
    page_b: str
    host_a: str
    host_b: str


class PackingResult(NamedTuple):
    indices: tuple[int, ...]
    search_nodes: int
    root_colors: int


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def memberships(resources):
    uses = defaultdict(int)
    for i, keys in enumerate(resources):
        for key in keys:
            uses[key] |= 1 << i
    return uses


def compatibility(resources):
    uses = memberships(resources)
    all_options = (1 << len(resources)) - 1
    graph = []
    for i, keys in enumerate(resources):
        collisions = 1 << i
        for key in keys:
            collisions |= uses[key]
        graph.append(all_options ^ collisions)
    return graph


def greedy_colors(graph, candidates):
    classes = []
    while candidates:
        same_color = candidates
        color = []
        while same_color:
            bit = same_color & -same_color
            vertex = bit.bit_length() - 1
            color.append(vertex)
            candidates ^= bit
            same_color = (same_color ^ bit) & ~graph[vertex]
        classes.append(color)
    return classes


def exact_clique(graph, active):
    """Integer search with a proper coloring bound at each residual search node."""
    best = ()
    nodes = 0

    def search(chosen, candidates):
        nonlocal best, nodes
        nodes += 1
        if len(chosen) > len(best):
            best = chosen
        classes = greedy_colors(graph, candidates)
        for upper in range(len(classes), 0, -1):
            for vertex in reversed(classes[upper - 1]):
                if len(chosen) + upper <= len(best):
                    return
                search(chosen + (vertex,), candidates & graph[vertex])
                candidates ^= 1 << vertex

    search((), active)
    return PackingResult(tuple(sorted(best)), nodes, len(greedy_colors(graph, active)))


def independent_milp(resources, active):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    used = [resources[i] for i in bits(active)]
    if not used:
        return 0
    rows, cols = [], []
    resource_ids = {}
    for i, keys in enumerate(used):
        for key in sorted(keys):
            rows.append(resource_ids.setdefault(key, len(resource_ids)))
            cols.append(i)
    matrix = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(resource_ids), len(used)))
    result = milp(-np.ones(len(used)), integrality=np.ones(len(used)),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, 0, 1),
                  options={"mip_rel_gap": 0.0, "time_limit": 30.0})
    require(result.status == 0 and result.success, "independent MILP could not certify optimum")
    primal = int(round(-result.fun))
    dual = int(round(-result.mip_dual_bound))
    require(primal == dual and abs(result.fun + primal) < 1e-6 and abs(result.mip_dual_bound + dual) < 1e-6,
            "independent MILP lacks matching integer primal and dual")
    return dual


def resources_for(options, rows, variant):
    resources = []
    for option in options:
        keys = {("row", option.row), ("claim", option.family), ("page", option.page_a), ("page", option.page_b)}
        if variant != "relax_host":
            keys.update((("host", option.host_a), ("host", option.host_b)))
        if variant == "all_reported_hosts_and_pages":
            for answer in rows[option.row].answers:
                if answer.page:
                    keys.update((("page", answer.page), ("host", answer.host)))
        if variant == "transitive_host_component":
            keys.add(("host_component", option.host_component))
        resources.append(keys)
    return resources


def witness_is_disjoint(resources, indices, active):
    seen = set()
    for i in indices:
        require(active & (1 << i) and seen.isdisjoint(resources[i]), "solver witness overlaps a forbidden resource")
        seen.update(resources[i])


def admissible_pairs(row):
    extracts = [
        answer for answer in row.answers
        if answer.type_ == "extractive" and answer.page and answer.host and answer.text and answer.archive_day
    ]
    for a, b in combinations(sorted(extracts, key=lambda x: (x.page, x.host, x.archive_day, x.text)), 2):
        if a.page != b.page and a.host != b.host and a.text != b.text:
            yield a, b


def option_universe(rows, families, host_components, parent):
    options = []
    cardinalities = {}
    instances = 0
    for i, row in enumerate(rows):
        if row.label != "Conflicting Evidence/Cherrypicking":
            continue
        choices = set()
        for a, b in admissible_pairs(row):
            choices.add(Option(i, families[i], host_components[i], a.page, b.page, a.host, b.host))
            instances += 1
        if choices:
            cardinalities[i] = len(choices)
            options.extend(sorted(choices))
    require(len(cardinalities) == parent["archive_qualified_cases"], "frozen rows do not reproduce")
    require(len({o.family for o in options}) == parent["exact_claim_page_components"], "frozen exact families do not reproduce")
    require(len({o.host_component for o in options}) == parent["transitive_evidence_host_components"],
            "frozen transitive host families do not reproduce")
    return options, cardinalities, instances


def anonymous_certificate(options, indices):
    seen = {"family": {}, "host": {}, "page": {}}

    def alias(kind, value):
        mapping = seen[kind]
        return mapping.setdefault(value, len(mapping) + 1)

    return [{
        "committed_projection_ordinal": i,
        "claim_partition_ordinal": alias("family", options[i].family),
        "slot_a_host_ordinal": alias("host", options[i].host_a),
        "slot_b_host_ordinal": alias("host", options[i].host_b),
        "slot_a_page_ordinal": alias("page", options[i].page_a),
        "slot_b_page_ordinal": alias("page", options[i].page_b),
    } for i in indices]


def analyze(rows, families, host_components, plan):
    options, cardinalities, instances = option_universe(rows, families, host_components,
                                                       plan["inputs"]["selection_receipt"])
    active = (1 << len(options)) - 1
    largest_family = Counter(families).most_common(1)[0][0]
    full_resources = resources_for(options, rows, "primary")
    primary_graph = compatibility(full_resources)
    without_largest = sum(1 << i for i, option in enumerate(options) if option.family != largest_family)
    fit_variants = {
        "selected_host_page_claim_exclusive": (full_resources, active),
        "selected_page_claim_exclusive_host_reuse": (resources_for(options, rows, "relax_host"), active),
        "all_reported_host_page_and_claim_exclusive": (resources_for(options, rows, "all_reported_hosts_and_pages"), active),
        "require_distinct_transitive_host_component": (resources_for(options, rows, "transitive_host_component"), active),
        "selected_host_page_claim_exclusive_without_largest_exact_family": (full_resources, without_largest),
    }
    solutions = {}
    comparison = {}
    for name, (resources, permitted) in fit_variants.items():
        graph = primary_graph if resources is full_resources else compatibility(resources)
        found = exact_clique(graph, permitted)
        witness_is_disjoint(resources, found.indices, permitted)
        checked = independent_milp(resources, permitted)
        require(checked == len(found.indices), "integer graph and MILP optimum disagree")
        solutions[name] = found.indices
        comparison[name] = {
            "eligible_options": permitted.bit_count(),
            "optimum_claim_families": len(found.indices),
            "independent_integer_milp_bound": checked,
            "root_greedy_colors": found.root_colors,
            "exact_search_nodes": found.search_nodes,
        }
    reference = "selected_host_page_claim_exclusive"
    reference_size = len(solutions[reference])
    conflict_classes = greedy_colors(primary_graph, active)
    require(len(conflict_classes) == reference_size, "anonymous cover does not prove the matching upper bound")
    require(sorted(i for group in conflict_classes for i in group) == list(range(len(options))),
            "coloring certificate does not cover every frozen option once")
    require(all(full_resources[i] & full_resources[j] for group in conflict_classes for i, j in combinations(group, 2)),
            "inconsistent pairwise conflict in coloring certificate")
    host_masks = {key[1]: mask for key, mask in memberships(full_resources).items() if key[0] == "host"}
    removal_counts = Counter()
    essential_option_counts = []
    max_nodes = 0
    for used in host_masks.values():
        permitted = active ^ used
        found = exact_clique(primary_graph, permitted)
        witness_is_disjoint(full_resources, found.indices, permitted)
        max_nodes = max(max_nodes, found.search_nodes)
        loss = reference_size - len(found.indices)
        require(loss in (0, 1), "one host removal can disable at most one chosen pair")
        removal_counts[str(loss)] += 1
        if loss > 0:
            essential_option_counts.append(used.bit_count())
    incidence = {
        "options": options,
        "all_reported_host_page_resources": [sorted(keys) for keys in fit_variants["all_reported_host_page_and_claim_exclusive"][0]],
        "omit_largest_exact_family_mask": without_largest,
    }
    return {
        "projection_sha256": digest(json.dumps(incidence, sort_keys=True, separators=(",", ":")).encode()),
        "frozen_archive_qualified_cases": len(cardinalities),
        "admissible_archive_pair_instances": instances,
        "unique_packing_options": len(options),
        "options_per_case_histogram": {str(k): v for k, v in sorted(Counter(cardinalities.values()).items())},
        "selected_source_candidate_hosts": len(host_masks),
        "selected_source_candidate_pages": len({value for option in options for value in (option.page_a, option.page_b)}),
        "capacities": comparison,
        "one_host_removed": {
            "optimum_claim_loss_counts": dict(removal_counts),
            "essential_hosts": len(essential_option_counts),
            "essential_host_option_incidence_histogram": {
                str(k): v for k, v in sorted(Counter(essential_option_counts).items())
            },
            "maximum_candidate_options_sharing_any_host": max(mask.bit_count() for mask in host_masks.values()),
            "maximum_exact_search_nodes": max_nodes,
        },
        "primary_optimal_witness_without_names": anonymous_certificate(options, solutions[reference]),
        "primary_upper_bound_conflict_classes_without_names": conflict_classes,
        "passes_preregistered_eight_family_gate": reference_size >= plan["launch_gate"]["independent_claims"],
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--parent-replay", type=Path, required=True)
    cli.add_argument("--parent-aggregate", type=Path, required=True)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan_raw = (BASE / "protocol.json").read_bytes()
    plan = json.loads(plan_raw)
    lock = json.loads((BASE / "lock.json").read_bytes())
    require(digest(plan_raw) == lock["protocol_sha256"], "protocol lock mismatch")
    raw = args.train.read_bytes()
    require(digest(raw) == plan["inputs"]["train_member_sha256"], "train file does not match parent commitment")
    require(digest(args.parent_aggregate.read_bytes()) == plan["inputs"]["published_parent_aggregate_sha256"],
            "parent aggregate does not match parent commitment")
    manifest = json.loads((args.parent_replay / "publication-manifest.json").read_bytes())
    replay_paths = ("acquire_train.py", "census.py", "protocol.json", "lock.json", "schema-amendment.json")
    for name in replay_paths:
        require(digest((args.parent_replay / name).read_bytes()) == manifest["replay_files"][name],
                "parent replay source does not match the publication")
    sys.path.insert(0, str(args.parent_replay.resolve()))
    from census import claims, components

    previous = json.loads((args.parent_replay / "protocol.json").read_bytes())
    rows, _ = claims(raw, previous["bounds"])
    result = analyze(rows, components(rows), components(rows, evidence_hosts=True), plan)
    out = {
        "protocol_sha256": digest(plan_raw),
        "train_member_sha256": digest(raw),
        "scope": plan["scope"],
        "result": result,
    }
    with args.output.open("x") as f:
        f.write(json.dumps(out, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
