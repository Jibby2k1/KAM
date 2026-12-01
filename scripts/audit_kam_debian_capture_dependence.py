#!/usr/bin/env python3
"""Reproduce the published Debian capture and source-dependence aggregate."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path
import re
import sys


REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "scripts/replay_inputs/debian_snapshot_audit/archive"
REGISTERED_PINS_SHA = "024fedf386c80536089a363d81e891d34acc6fcccaccffc97c7a540dedd80799"
REGISTERED_CAPTURE_AUDIT = "28027317ef4bd6a9f1e21fe19ca3e66c337e1eef03294be900949c57b53af4b9"
REGISTERED_WITNESS = "b51d0c4a46d39e17a99d5330b67b85d0208160c7bc2ad925a6f9a1e266c78299"
REGISTERED_SOURCE = "d07a304c808494426a7cbff977fcbe0f8c5fd5d868b9821914b4e2ee9c84f567"
PHASES = ("fit", "development")


def file_hash(path):
    checksum = sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def key3(key):
    package, codename, component, arch, field = key
    assert codename in {"sid", "trixie"} and (component, arch, field) == ("main", "amd64", "Version")
    return package, codename, arch


class Components:
    def __init__(self):
        self.parents = {}

    def find(self, node):
        parent = self.parents.setdefault(node, node)
        while parent != node:
            self.parents[node] = self.parents[parent]
            node, parent = parent, self.parents[parent]
        return node

    def union(self, one, two):
        a, b = sorted((self.find(one), self.find(two)))
        self.parents[b] = a


def project_case(record, phase, block, indexes, captures):
    left, right = block
    before, exact_before, _ = indexes.state(left)
    after, exact_after, _ = indexes.state(right)
    query = key3(record["common_query"])
    assert record["case_id"] == digest((phase, left, right, query))
    current = record["view_intervention"]["current"]
    sham = record["view_intervention"]["sham"]
    no_op = record["view_intervention"]["no_op"]
    assert current[0] == sham[0] == no_op[0] == "put" and key3(current[1]) == query
    donor_key, control = key3(sham[1]), key3(no_op[1])
    assert donor_key != query and query[1] == donor_key[1] == "sid"
    assert control == (query[0], "trixie", query[2])
    assert current[2] == exact_after[query] and exact_before[query] != exact_after[query]
    assert sham[2] == exact_after[donor_key] and exact_before[donor_key] != exact_after[donor_key]
    assert no_op[2] == exact_before[control] == exact_after[control]
    grouping = indexes.components
    target_group, sham_group, control_group = (
        grouping.find(before[key][1]) for key in (query, donor_key, control)
    )
    assert target_group == control_group and sham_group != target_group
    assert grouping.find(after[query][1]) == target_group and grouping.find(after[donor_key][1]) == sham_group
    all_groups = set()
    for prefix in ("common_prefill", "common_suffix"):
        for encoded, value in record[prefix]:
            address = key3(encoded)
            assert exact_before[address] == value
            if prefix == "common_suffix":
                assert exact_after[address] == value
            all_groups.add(grouping.find(before[address][1]))
    assert {target_group, sham_group} <= all_groups
    return {
        "case_id": record["case_id"],
        "publication_block_id": record["publication_block_id"],
        "block": block,
        "captures": (captures[left], captures[right]),
        "pair": (target_group, sham_group),
        "all_groups": all_groups,
    }


def witness(episodes):
    pairs = defaultdict(dict)
    for row in episodes:
        edge, case = row["pair"], row["case_id"]
        group = pairs[row["block"]]
        group[edge] = min(group.get(edge, case), case)
    selected, used, blocks = set(), set(), set()

    def take(block, group, edge):
        assert not set(edge) & used
        selected.add(group[edge])
        blocks.add(block)
        used.update(edge)

    for block in sorted(pairs, key=lambda key: (len(pairs[key]), key)):
        group = pairs[block]
        first = next((pair for pair in sorted(group) if not set(pair) & used), None)
        if first is not None:
            take(block, group, first)
    first_pass = len(blocks)
    for block, group in sorted(pairs.items()):
        for edge in sorted(group):
            if not set(edge) & used:
                take(block, group, edge)
    assert len(used) == len(selected) * 2
    assert all(set(pair) & used for group in pairs.values() for pair in group)
    return selected, used, len(blocks), first_pass


def optimal_schedule(blocks, effective):
    ordered = sorted(blocks, key=lambda edge: (effective[edge[1]], effective[edge[0]]))
    chosen = []
    for block in ordered:
        if not chosen or effective[block[0]] > effective[chosen[-1][1]]:
            chosen.append(block)
    exact = 0
    for size in range(len(ordered) + 1):
        if any(len({effective[stamp] for edge in item for stamp in edge}) == 2 * size
               for item in combinations(ordered, size)):
            exact = size
    assert len(chosen) == exact
    return chosen


def edges_rank(blocks, chronology):
    lookup = {block: i for i, block in enumerate(zip(chronology, chronology[1:]), start=1)}
    return sorted(lookup[block] for block in blocks)


def metadata_bound(total, witness_count):
    edges = tuple((n, n + 1) for n in range(total))
    clocks = {i: i for i in range(total + 1)}
    sizes = Counter(len(optimal_schedule(available, clocks)) for available in combinations(edges, witness_count))
    return dict(sorted(sizes.items()))


def schedule_summary(blocks, chronology, captures, release):
    schedule = optimal_schedule(blocks, captures)
    used = {cutoff for block in schedule for cutoff in block}
    sid = {release[cutoff, "sid"]["signed_release_date"] for cutoff in used}
    stable = {release[cutoff, "trixie"]["inrelease_sha256"] for cutoff in used}
    assert len(sid) == len(used)
    return {
        "registered_supported_edges_one_based": edges_rank(blocks, chronology),
        "capture_disjoint_maximum": len(schedule),
        "permitted_schedule_edges_one_based": edges_rank(schedule, chronology),
        "effective_capture_endpoints": [
            [captures[left], captures[right]] for left, right in schedule
        ],
        "distinct_sid_signed_release_dates_at_selected_endpoints": len(sid),
        "distinct_trixie_signed_envelopes_at_selected_endpoints": len(stable),
    }


def source_edges(index, chronology, frozen_source, changes_for, group_shams):
    prior = set()
    grouping = index.components
    choices = defaultdict(set)
    count = 0
    seen_target, seen_donor = set(), set()
    for left, right in zip(chronology, chronology[1:]):
        before, _, _ = index.state(left)
        after, _, _ = index.state(right)
        changes, target, _ = changes_for(before, after, prior, grouping)
        matched = group_shams(target, changes)
        count += len(matched)
        seen_target.update(target[key]["source_group"] for key in matched)
        seen_donor.update(changes[key] for key in matched.values())
        if matched:
            choices[left, right].update((target[key]["source_group"], changes[donor])
                                       for key, donor in matched.items())
    assert count == frozen_source["matched_sham_target_addresses"]
    assert len(choices) == frozen_source["sampled_blocks_with_matched_shams"]
    assert len(seen_target) == frozen_source["distinct_coalesced_target_groups"]
    assert len(seen_donor) == frozen_source["distinct_coalesced_sham_groups"]
    return choices


def registered_witness(choices, frozen):
    used, chosen = set(), []
    for block in sorted(choices, key=lambda block: (len(choices[block]), block)):
        pair = next((pair for pair in sorted(choices[block]) if not set(pair) & used), None)
        if pair is not None:
            chosen.append((block, pair))
            used.update(pair)
    assert len({block for block, _ in chosen}) == frozen["publication_blocks_covered_in_first_pass"]
    for block, candidates in sorted(choices.items()):
        for pair in sorted(candidates):
            if not set(pair) & used:
                chosen.append((block, pair))
                used.update(pair)
    supported = {block for block, _ in chosen}
    assert len(chosen) == frozen["group_disjoint_case_witnesses"]
    assert len(supported) == frozen["publication_blocks_with_witness"]
    assert len(used) == frozen["groups_used_without_role_reuse"]
    return supported


def prospective_six(blocks, choices, cap=100_000):
    calls = 0
    interrupted = False

    def search(remaining, used):
        nonlocal calls, interrupted
        calls += 1
        if calls > cap:
            interrupted = True
            return None
        if not remaining:
            return {}
        viable = {edge: [pair for pair in sorted(choices.get(edge, ())) if not set(pair) & used]
                  for edge in remaining}
        branch = min(viable, key=lambda edge: (len(viable[edge]), edge))
        for pair in viable[branch]:
            child = search(remaining - {branch}, used | set(pair))
            if child is not None:
                child[branch] = pair
                return child
            if interrupted:
                break
        return None

    result = search(set(blocks), set())
    if result is not None:
        assert len(result) == len(blocks)
        assert len(set(group for pair in result.values() for group in pair)) == 2 * len(blocks)
    return {
        "witness_found_in_fixed_source_matches": result is not None,
        "search_complete": not interrupted,
        "search_nodes": calls,
        "capture_disjoint_blocks": len(result) if result is not None else 0,
        "role_groups_unique_across_target_and_sham": result is not None,
    }


def graph_stats(rows, label):
    components = Components()
    anchor = {}
    group_degree = Counter()
    for row in rows:
        case = row["case"]
        components.find(case)
        groups = row[label]
        group_degree.update(groups)
        for group in groups:
            components.union(case, anchor.setdefault(group, case))
    sizes = Counter(components.find(row["case"]) for row in rows)
    counts = Counter(sizes.values())
    touched = sum(any(group_degree[group] > 1 for group in row[label]) for row in rows)
    return {
        "components": len(sizes),
        "largest_component_cases": max(sizes.values(), default=0),
        "singleton_cases": counts[1],
        "component_size_histogram": dict(sorted(counts.items())),
        "distinct_source_groups": len(group_degree),
        "cases_touching_reused_group": touched,
        "maximum_cases_sharing_one_group": max(group_degree.values(), default=0),
    }


def expansion_plan(manifest, chronology, support_maximum):
    available = manifest["compressed_budget_bytes"] - manifest["unique_compressed_bytes"]
    sizing = {}
    for quantity in (2, 4):
        sample = set(chronology[-quantity:])
        unique = {item["sha256"]: item["bytes"] for row in manifest["releases"]
                  if row["requested_import"] in sample for item in row["indexes"].values()}
        sizing[str(quantity)] = sum(unique.values())
    return {
        "needed_additional_qualified_capture_disjoint_blocks_for_current_registered_witness": max(0, 6-support_maximum),
        "remaining_original_signed_byte_cap": available,
        "historical_recent_capture_cost_comparators_deduplicated_bytes": sizing,
        "pending_requested_utc_windows": [
            ["20260530T000000Z", "20260606T000000Z"],
            ["20260613T000000Z", "20260620T000000Z"],
        ],
        "rule": (
            "If expansion is chosen, acquire the first fixed pair before the reserve pair. Authenticate envelopes "
            "and freeze latest available effective UTC captures at or before each request. Require all endpoints "
            "distinct from registered captures and each other, and strictly increasing sid signed Release Dates. "
            "Both codenames must use the same effective capture within each endpoint. Count only exact signed "
            "main amd64 Packages and Sources paths; deduplicate and cap actual newly signed index bytes before "
            "bulk retrieval. Preserve previous materialization, coalesce new and old source metadata jointly, "
            "and exclude any group linked to existing fit or development writer/context/suffix records or already "
            "selected evaluation target/sham groups. Keep genuine same-block shams and stable alternate-codename "
            "controls. Assign disjoint auxiliary group banks to chosen publication blocks if used in scoring."
        ),
        "additional_sources_acquired": 0,
    }


def fit_phase(index, replay, phases, phase, captures, releases, material, expected):
    timeline = phases[phase]
    blocks = {digest((phase, left, right)): (left, right) for left, right in zip(timeline, timeline[1:])}
    sealed_inputs = replay / "fit-development" / f"{phase}-inputs.jsonl.gz"
    assert file_hash(sealed_inputs) == material["input_receipt_sha256"]
    rows, proofs, collected_groups = [], [], set()
    with gzip.open(sealed_inputs, "rb") as data:
        for line in data:
            raw = json.loads(line)
            selected = blocks[raw["publication_block_id"]]
            verified = project_case(raw, phase, selected, index, captures)
            before, _, _ = index.state(selected[0])
            grouping = index.components
            primary = set(verified["pair"])
            prefix = {grouping.find(before[key3(row[0])][1]) for row in raw["common_prefill"]}.difference(primary)
            suffix = {grouping.find(before[key3(row[0])][1]) for row in raw["common_suffix"]}
            assert (len(prefix), len(suffix)) == (96, 32)
            assert not (prefix & suffix or (prefix | suffix) & primary)
            assert verified["all_groups"] == prefix | suffix | primary
            collected_groups.update(verified["all_groups"])
            proofs.append(verified)
            rows.append({
                "case": raw["case_id"],
                "block": selected,
                "target_sham_only": primary,
                "auxiliary_prefill_only": prefix,
                "auxiliary_visible_suffix_only": suffix,
                "any_auxiliary_only": prefix | suffix,
                "all_observed_groups": prefix | suffix | primary,
            })
    assert len(rows) == material["cases"] == expected["registered_match_addresses_crosschecked"]
    assert len({row["case"] for row in rows}) == len(rows)
    assert digest(sorted(collected_groups)) == material["observed_family_set_sha256"]
    selected, role_groups, covered, first = witness(proofs)
    assert (len(selected), len(role_groups), covered, first) == (
        expected["group_disjoint_case_witnesses"], expected["groups_used_without_role_reuse"],
        expected["publication_blocks_with_witness"], expected["publication_blocks_covered_in_first_pass"],
    )
    witness_rows = [row for row in rows if row["case"] in selected]
    labels = ("target_sham_only", "auxiliary_prefill_only", "auxiliary_visible_suffix_only",
              "any_auxiliary_only", "all_observed_groups")
    return {
        "phase_cases": len(rows),
        "registered_witness_cases": len(witness_rows),
        "capture_schedule": schedule_summary({row["block"] for row in witness_rows}, timeline, captures, releases),
        "full_panel_no_time_links": {name: graph_stats(rows, name) for name in labels},
        "witness_no_time_links": {name: graph_stats(witness_rows, name) for name in labels},
    }


def verify_relocated_runtime(replay):
    seal = read(replay / "replay-verification.json")
    assert seal["verified"] and seal["stage"] == "materialization"
    assert seal["public_pins_sha256"] == REGISTERED_PINS_SHA
    for relative in ("pilot/fetch.py", "pilot/audit.py", "main/fetch_release.py",
                     "main/fetch_indexes.py", "main/audit_main.py"):
        expected = (ARCHIVE / relative).read_bytes()
        if relative == "main/audit_main.py":
            path = ("PILOT = Path(" + repr(str(replay / "pilot")) + ")").encode()
            expected, replacements = re.subn(rb"(?m)^PILOT = Path\([^\n]+\)$", lambda _: path, expected)
            assert replacements == 1
        assert (replay / relative).read_bytes() == expected, relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified_private_replay", type=Path)
    parser.add_argument("output_aggregate_receipt", type=Path)
    args = parser.parse_args()
    replay = args.verified_private_replay.resolve()
    verify_relocated_runtime(replay)
    main_root = replay / "main"
    sys.path.insert(0, str(main_root))
    from audit_main import Indexes, changes_for, group_shams

    original_path = REPO / "results/general_benchmarks_evidence_loss/ld-debian-capture-independence.json"
    assert file_hash(original_path) == REGISTERED_CAPTURE_AUDIT
    original = read(original_path)
    assert file_hash(main_root / "group-unique-witness.json") == REGISTERED_WITNESS
    assert file_hash(main_root / "main-qualification.json") == REGISTERED_SOURCE
    published_witness = read(main_root / "group-unique-witness.json")["cohorts"]
    published_source = read(main_root / "main-qualification.json")["cohorts"]
    material = read(replay / "fit-development/aggregate-receipt.json")["cohorts"]
    manifest = read(main_root / "snapshots/signed-budget.json")
    phases = read(main_root / "plan.json")["plan_time_groups"]
    releases = {(row["requested_import"], row["codename"]): row for row in manifest["releases"]}
    captures = {date: row["effective_import"] for (date, code), row in releases.items() if code == "sid"}
    assert all(releases[d, "trixie"]["effective_import"] == actual for d, actual in captures.items())
    index = Indexes(manifest["releases"])
    fitting = {phase: fit_phase(index, replay, phases, phase, captures, releases,
                               material[phase], published_witness[phase]) for phase in PHASES}
    print("Verified fit and development source and background dependencies.", flush=True)
    period = phases["evaluation"]
    choices = source_edges(index, period, published_source["evaluation"], changes_for, group_shams)
    included = registered_witness(choices, published_witness["evaluation"])
    scheduled = schedule_summary(included, period, captures, releases)
    optimum = optimal_schedule(choices, captures)
    assert len(optimum) == 6
    prospective = prospective_six(optimum, choices)
    prospective["candidate_edges_one_based"] = edges_rank(optimum, period)
    expected_eval = original["evaluation_source_only"]
    evidence = {
        "fit_and_development": fitting,
        "evaluation_source_only": {
            "campaign_aggregate_count_ambiguity": metadata_bound(
                len(period) - 1, published_witness["evaluation"]["publication_blocks_with_witness"]),
            "registered_witness_schedule": scheduled,
            "full_registered_matched_source_blocks": len(choices),
            "prospective_alternative_schedule": prospective,
            "boundary": expected_eval["boundary"],
        },
        "low_cost_expansion_option": expansion_plan(manifest, period, scheduled["capture_disjoint_maximum"]),
    }
    # JSON normalization matches serialized integer histogram keys.
    assert json.loads(canonical(evidence)) == {name: original[name] for name in evidence}
    result = {
        "protocol": "kam-debian-capture-independence-public-replay-verification-v1",
        "registered_aggregate_sha256": REGISTERED_CAPTURE_AUDIT,
        "registered_capture_and_dependence_results_reproduced": True,
        "fit_dev_cases_audited": {phase: fitting[phase]["phase_cases"] for phase in PHASES},
        "evaluation_capture_disjoint_maximum": scheduled["capture_disjoint_maximum"],
        "prospective_capture_disjoint_witness_blocks": prospective["capture_disjoint_blocks"],
        "additional_source_bytes_downloaded": 0,
    }
    with args.output_aggregate_receipt.open("xb") as output:
        output.write(json.dumps(result, indent=2, sort_keys=True).encode() + b"\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
