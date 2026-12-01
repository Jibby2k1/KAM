#!/usr/bin/env python3
"""Independently verify the frozen six-block source-role and auxiliary-bank result."""

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

import networkx as nx

from audit_kam_debian_capture_dependence import file_hash, verify_relocated_runtime


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
PLAN_PATH = REPO / "scripts/replay_inputs/debian_six_block_feasibility/plan.json"
PLAN_DIGEST = "2e20b5a67c3c5ba8c7110fa525e94a7675e3565c71243296dc70a0ca48332963"
REGISTERED_SIX_DIGEST = "5a99f1684eeb6701001a5c47d460a8080c94cc27f152feaa4a85f7c3f67eabc5"
MATCHER_DIGEST = "41930910962d79c5da2da89788ead7819730daccb2858d72df3df7c55d893ee1"


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    saved = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(saved.encode("ascii")).hexdigest()


class OpaqueIndexes:
    def __init__(self, catalog, projection_loader):
        self.releases = catalog.releases
        self.components = catalog.components
        self.load_projection = projection_loader
        self.tokens = {}

    def opaque(self, literal):
        return self.tokens.setdefault(literal, len(self.tokens))

    @lru_cache(maxsize=3)
    def opaque_state(self, capture):
        states = {}
        for code in ("sid", "trixie"):
            source_cutoff = self.releases[capture, code]["indexes"]
            known_sources = {
                (record["Package"], record["Version"])
                for record in self.load_projection(source_cutoff["main/source/Sources.xz"]["sha256"], "sources")
            }
            packages = self.load_projection(source_cutoff["main/binary-amd64/Packages.xz"]["sha256"], "packages")
            for package, version, source, source_version, independent in packages["rows"]:
                assert version == independent
                if (source, source_version) not in known_sources:
                    continue
                address = package, code, "amd64"
                assert address not in states
                states[address] = self.opaque(version), source
        return states


def fit_dev_exclusion(index, schedule, material, replay):
    excluded = set()
    sizes = {}
    for phase in ("fit", "development"):
        group = schedule[phase]
        before_blocks = {digest((phase, left, right)): left for left, right in zip(group, group[1:])}
        groups = set()
        stream = replay / "fit-development" / f"{phase}-inputs.jsonl.gz"
        assert file_hash(stream) == material[phase]["input_receipt_sha256"]
        count = 0
        with gzip.open(stream, "rb") as data:
            for line in data:
                row = json.loads(line)
                before = index.opaque_state(before_blocks[row["publication_block_id"]])
                for segment in ("common_prefill", "common_suffix"):
                    for key, value in row[segment]:
                        package, codename, component, arch, field = key
                        assert (component, arch, field) == ("main", "amd64", "Version")
                        token, source = before[package, codename, arch]
                        assert token == index.opaque(value)
                        groups.add(index.components.find(source))
                count += 1
        assert count == material[phase]["cases"]
        assert digest(sorted(groups)) == material[phase]["observed_family_set_sha256"]
        assert not groups & excluded
        sizes[phase] = len(groups)
        excluded.update(groups)
    return excluded, sizes


def source_graph(index, timestamps, fixed, registered, changes_for, group_shams):
    grouping = index.components
    visited = set()
    target_groups, donor_groups, bank = set(), set(), {}
    kept, matched_counts, all_matches = {}, {}, 0
    for pos, (left, right) in enumerate(zip(timestamps, timestamps[1:]), start=1):
        before, after = index.opaque_state(left), index.opaque_state(right)
        changes, eligible, _ = changes_for(before, after, visited, grouping)
        # Source stage uses opaque equality only. Keep family pairs and counts.
        matches = group_shams(eligible, changes)
        assert len(matches) == len(eligible)
        all_matches += len(matches)
        target_groups.update(row["source_group"] for row in eligible.values())
        donor_groups.update(changes[key] for key in matches.values())
        if pos not in fixed:
            continue
        selected = {tuple(sorted((eligible[key]["source_group"], changes[donor])))
                    for key, donor in matches.items()}
        kept[pos] = selected
        matched_counts[pos] = len(matches)
        stable_groups = {grouping.find(source) for key, (token, source) in before.items()
                         if after.get(key) == (token, source)}
        bank[pos] = stable_groups
    assert all_matches == registered["matched_sham_target_addresses"]
    assert len(target_groups) == registered["distinct_coalesced_target_groups"]
    assert len(donor_groups) == registered["distinct_coalesced_sham_groups"]
    assert set(kept) == set(bank) == set(fixed)
    role_groups = target_groups | donor_groups
    return kept, bank, matched_counts, role_groups


def certified_matching(adjacency):
    graph = nx.Graph()
    graph.add_nodes_from(sorted({v for edge in adjacency for v in edge}))
    graph.add_edges_from(sorted(adjacency))
    if not adjacency:
        return set(), {"exact_optimum": 0, "integer_vertex_odd_set_dual_verified": True}
    matcher = inspect.unwrap(nx.algorithms.matching.max_weight_matching)
    source = inspect.getsource(matcher)
    assert nx.__version__ == "3.6.1" and sha256(source.encode()).hexdigest() == MATCHER_DIGEST
    body = source[source.index("def max_weight_matching("):]
    exit_line = "return matching_dict_to_set(mate)"
    assert body.count(exit_line) == 1
    certifier = (
        "return (matching_dict_to_set(mate), dict(dualvar), "
        "[(tuple(blossom.leaves()), val) for blossom, val in blossomdual.items() if val])"
    )
    runner = dict(matcher.__globals__)
    exec(compile(body.replace(exit_line, certifier), "<networkx-integer-dual>", "exec"), runner)
    selected, vertex, odd_sets = runner["max_weight_matching"](graph, maxcardinality=False)
    chosen = {tuple(sorted(edge)) for edge in selected}
    assert chosen <= adjacency
    assert len({node for edge in chosen for node in edge}) == 2 * len(chosen)
    assert set(vertex) == set(graph) and all(type(v) is int and v >= 0 for v in vertex.values())
    membership = defaultdict(set)
    bound_twice = sum(vertex.values())
    for n, (leaves, value) in enumerate(odd_sets):
        assert type(value) is int and value > 0 and len(leaves) >= 3 and len(leaves) % 2 == 1
        assert len(leaves) == len(set(leaves)) and set(leaves) <= set(graph)
        bound_twice += value * (len(leaves) - 1)
        for leaf in leaves:
            membership[leaf].add(n)
    for a, b in adjacency:
        shared = sum(odd_sets[n][1] for n in membership[a] & membership[b])
        assert vertex[a] + vertex[b] + 2 * shared >= 2
    assert bound_twice == 2 * len(chosen)
    proof = {
        "exact_optimum": len(chosen),
        "source_group_vertices": graph.number_of_nodes(),
        "distinct_group_pair_edges": graph.number_of_edges(),
        "twice_integer_dual_objective": bound_twice,
        "positive_odd_sets_in_dual": len(odd_sets),
        "integer_vertex_odd_set_dual_verified": True,
        "networkx_version": nx.__version__,
        "stock_matching_algorithm_sha256": sha256(source.encode()).hexdigest(),
    }
    return chosen, proof


def hall_flow(options, blocks):
    idx = {block: 1 << i for i, block in enumerate(blocks)}
    masks = defaultdict(list)
    for token, available in sorted(options.items()):
        if available:
            mask = sum(idx[block] for block in available)
            masks[mask].append(token)
    full = (1 << len(blocks)) - 1
    limits = [
        (sum(len(tokens) for mask, tokens in masks.items() if mask & candidate) // candidate.bit_count(),
         candidate)
        for candidate in range(1, full + 1)
    ]
    cap, binding = min(limits)
    graph = nx.DiGraph()
    source, drain = "s", "t"
    graph.add_nodes_from((source, drain))
    for mask, tokens in sorted(masks.items()):
        graph.add_edge(source, ("mask", mask), capacity=len(tokens))
        for block in blocks:
            if mask & idx[block]:
                graph.add_edge(("mask", mask), ("block", block), capacity=len(tokens))
    for block in blocks:
        graph.add_edge(("block", block), drain, capacity=cap)
    flow, paths = nx.maximum_flow(graph, source, drain, flow_func=nx.algorithms.flow.edmonds_karp)
    assert flow == cap * len(blocks)
    allocation = {block: [] for block in blocks}
    used = set()
    for mask, tokens in sorted(masks.items()):
        offset = 0
        for block in blocks:
            number = paths[("mask", mask)].get(("block", block), 0)
            assigned = tokens[offset:offset + number]
            assert not any(token in used or block not in options[token] for token in assigned)
            allocation[block].extend(assigned)
            used.update(assigned)
            offset += number
    assert len(used) == flow and all(len(values) == cap for values in allocation.values())
    return cap, [block for block in blocks if binding & idx[block]], allocation


def mandatory_witness(by_block, blocks):
    def recurse(remaining, used):
        if not remaining:
            return {}
        viable = {block: [edge for edge in sorted(by_block[block]) if not set(edge) & used]
                  for block in remaining}
        current = min(viable, key=lambda b: (len(viable[b]), b))
        for edge in viable[current]:
            suffix = recurse(remaining - {current}, used | set(edge))
            if suffix is not None:
                suffix[current] = edge
                return suffix
        return None
    answer = recurse(set(blocks), set())
    assert answer is not None
    return answer


def roles(by_block, blocks):
    available = defaultdict(set)
    for block in blocks:
        for pair in by_block[block]:
            available[pair].add(block)
    best, certificate = certified_matching(set(available))
    balanced, limiting, assigned = hall_flow({pair: available[pair] for pair in best}, blocks)
    anchored = {}
    if balanced == 0:
        anchored = mandatory_witness(by_block, blocks)
        used = {node for edge in anchored.values() for node in edge}
        best, _ = certified_matching({edge for edge in available if not set(edge) & used})
        balanced, limiting, assigned = hall_flow({pair: available[pair] for pair in best}, blocks)
    present = {pair for values in assigned.values() for pair in values}
    for pair in sorted(best - present):
        destination = min(available[pair], key=lambda block: (len(assigned[block]), block))
        assigned[destination].append(pair)
    for block, pair in anchored.items():
        assigned[block].append(pair)
    witness = [pair for block, pairs in assigned.items() for pair in pairs
               if block in available[pair]]
    assert sum(map(len, assigned.values())) == len(witness)
    assert len({v for edge in witness for v in edge}) == 2 * len(witness)
    assert all(assigned[block] for block in blocks)
    return {
        **certificate,
        "witness_count": len(witness),
        "role_unique_groups_in_witness": 2 * len(witness),
        "gap_to_exact_role_ceiling": certificate["exact_optimum"] - len(witness),
        "exact_ceiling_attained_with_all_blocks_nonempty": len(witness) == certificate["exact_optimum"],
        "per_block_counts": {block: len(assigned[block]) for block in blocks},
        "balanced_minimum_supported_by_selected_optimum": balanced,
        "balanced_limiting_block_subset": limiting,
        "largest_block_fraction": max(map(len, assigned.values())) / len(witness),
        "group_edge_witness_commitment": digest(assigned),
    }


def auxiliary(candidate, blocks, exclusions):
    sets = {block: values - exclusions for block, values in candidate.items()}
    options = defaultdict(set)
    for block, families in sets.items():
        for family in families:
            options[family].add(block)
    capacity, limiting, proof = hall_flow(options, blocks)
    assert not any(group in exclusions for values in proof.values() for group in values)
    return {
        "eligible_stable_groups_by_block": {block: len(sets[block]) for block in blocks},
        "common_eligible_stable_groups_across_all_blocks": len(set.intersection(*sets.values())),
        "union_eligible_stable_groups_across_blocks": len(options),
        "hall_subset_checks": (1 << len(blocks)) - 1,
        "exact_uniform_nonreused_bank_ceiling": capacity,
        "limiting_hall_subset": limiting,
        "simultaneously_allocated_group_counts": {block: len(proof[block]) for block in blocks},
        "bank_allocation_commitment": digest(proof),
    }


def clocks(bundle, timestamps, blocks):
    indexed = {(row["requested_import"], row["codename"]): row for row in bundle["releases"]}
    used = []
    stable = defaultdict(set)
    clock_sets = defaultdict(set)
    for edge in blocks:
        left, right = timestamps[edge-1:edge+1]
        for time in (left, right):
            active, control = indexed[time, "sid"], indexed[time, "trixie"]
            assert active["effective_import"] == control["effective_import"]
            used.append((active["effective_import"], active["signed_release_date"]))
            stable[control["inrelease_sha256"]].add(edge)
            clock_sets[edge].add(control["inrelease_sha256"])
    assert len(used) == len(set(used)) == 12 and used == sorted(used)
    assert len({capture for capture, _ in used}) == len({date for _, date in used}) == 12
    connected, observed = [], set()
    for start in blocks:
        if start in observed:
            continue
        remembered, queue = {start}, [start]
        while queue:
            current = queue.pop()
            for code in clock_sets[current]:
                additions = stable[code] - remembered
                remembered.update(additions)
                queue.extend(additions)
        observed.update(remembered)
        connected.append(len(remembered))
    return {
        "sid_effective_import_count": 12, "sid_distinct_signed_release_date_count": 12,
        "mutually_capture_disjoint_sid_pairs": 6, "trixie_distinct_control_envelopes": len(stable),
        "trixie_envelope_block_membership_sizes": sorted((len(value) for value in stable.values()), reverse=True),
        "connected_block_sizes_if_shared_trixie_envelopes_are_dependencies": sorted(connected, reverse=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified_private_replay", type=Path)
    parser.add_argument("output_aggregate_receipt", type=Path)
    args = parser.parse_args()
    replay = args.verified_private_replay.resolve()
    verify_relocated_runtime(replay)
    main_root = replay / "main"
    sys.path.insert(0, str(main_root))
    from audit_main import Indexes, changes_for, group_shams, load_projection

    prior = RESULTS / "ld-debian-capture-independence.json"
    expected = RESULTS / "ld-debian-six-block-source-feasibility.json"
    assert file_hash(PLAN_PATH) == PLAN_DIGEST
    assert file_hash(expected) == REGISTERED_SIX_DIGEST
    plan = read(PLAN_PATH)
    reference = read(expected)
    source_path = main_root / "main-qualification.json"
    assert file_hash(source_path) == plan["registered_source_receipt_sha256"]
    assert file_hash(prior) == plan["prior_capture_audit_sha256"]
    full = read(source_path)
    bundle = read(main_root / "snapshots/signed-budget.json")
    schedule = read(main_root / "plan.json")["plan_time_groups"]
    material = read(replay / "fit-development/aggregate-receipt.json")
    index = OpaqueIndexes(Indexes(bundle["releases"]), load_projection)
    blocked, used = fit_dev_exclusion(index, schedule, material["cohorts"], replay)
    print("Reconstructed and verified the locked fit and development family exclusions.", flush=True)
    blocks, timeline = plan["fixed_adjacent_edges_one_based"], schedule["evaluation"]
    by_block, background, pairs, protected = source_graph(
        index, timeline, blocks, full["cohorts"]["evaluation"], changes_for, group_shams
    )
    assert not protected & blocked
    assert digest(sorted(protected)) == material["source_component_protection"]["evaluation"]["protected_group_set_sha256"]
    result = roles(by_block, blocks)
    banks = auxiliary(background, blocks, blocked | protected)
    calendar = clocks(bundle, timeline, blocks)
    gates = {
        "strictly_more_than_256_role_unique_witness_cases": result["witness_count"] > plan["minimum_total_role_unique_cases_exclusive"],
        "every_fixed_block_has_role_unique_source_witness": min(result["per_block_counts"].values()) >= plan["minimum_role_witness_per_block"],
        "every_block_can_receive_128_disjoint_stable_auxiliary_groups":
            banks["exact_uniform_nonreused_bank_ceiling"] >= plan["auxiliary_bank_minimum_per_block"],
        "full_fit_development_exclusion_preserved": True,
        "exact_sid_capture_and_signed_publication_uniqueness": True,
    }
    actual = {
        "plan_sha256": PLAN_DIGEST,
        "fixed_adjacent_edges_one_based": blocks,
        "fit_development_group_exclusions": used,
        "combined_fit_development_excluded_groups": len(blocked),
        "all_registered_evaluation_role_protected_groups": len(protected),
        "registered_matched_typed_source_pairs_by_block": pairs,
        "role_capacity_and_witness": result, "auxiliary_bank_capacity": banks,
        "signed_clock_conditioning": calendar, "prelocked_gates": gates,
        "scope_passed": all(gates.values()), "source_only": True,
        "additional_source_bytes_downloaded": 0,
    }
    # JSON normalization matches serialized numeric block keys, and includes both allocation commitments.
    assert json.loads(json.dumps(actual, sort_keys=True)) == {key: reference[key] for key in actual}
    verification = {
        "protocol": "kam-ld06-debian-six-edge-source-only-public-replay-v1",
        "registered_negative_receipt_sha256": REGISTERED_SIX_DIGEST,
        "registered_source_gate_reproduced": True,
        "registered_scope_passed": reference["scope_passed"],
        "verified_role_capacity": result["exact_optimum"],
        "verified_stable_disjoint_auxiliary_family_ceiling": banks["exact_uniform_nonreused_bank_ceiling"],
        "additional_source_bytes_downloaded": 0,
    }
    with args.output_aggregate_receipt.open("xb") as stream:
        stream.write(json.dumps(verification, indent=2, sort_keys=True).encode() + b"\n")
    print(json.dumps(verification, sort_keys=True))


if __name__ == "__main__":
    main()
