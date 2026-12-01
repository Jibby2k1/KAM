#!/usr/bin/env python3
"""Check the count-only certified packing release on the public inputs."""

from itertools import combinations
import json
from random import Random

from packing import BASE, compatibility, digest, exact_clique, independent_milp, witness_is_disjoint


RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-averitec-source-host-packing.json"


def read(path):
    return json.loads(path.read_bytes())


def fixtures():
    rng = Random(4721)
    for n in range(1, 13):
        for _ in range(12):
            resources = [
                {("fixture", rng.randrange(n)) for _ in range(rng.randint(1, 4))}
                for _ in range(n)
            ]
            full = (1 << n) - 1
            solution = exact_clique(compatibility(resources), full)
            witness_is_disjoint(resources, solution.indices, full)
            brute_optimum = max(
                len(ids) for k in range(n + 1) for ids in combinations(range(n), k)
                if sum(len(resources[i]) for i in ids) == len(set().union(*(resources[i] for i in ids)))
            )
            assert len(solution.indices) == brute_optimum
    greedy_trap = [{("host", a), ("host", b)} for a, b in ((0, 1), (0, 2), (1, 3))]
    assert len(exact_clique(compatibility(greedy_trap), 7).indices) == independent_milp(greedy_trap, 7) == 2


def main():
    manifest = read(BASE / "publication-manifest.json")
    for name, sha in manifest["replay_files"].items():
        assert digest((BASE / name).read_bytes()) == sha
    assert digest(RESULT.read_bytes()) == manifest["aggregate_sha256"]
    aggregate = read(RESULT)
    result = aggregate["result"]
    assert aggregate["protocol_sha256"] == digest((BASE / "protocol.json").read_bytes())
    assert aggregate["protocol_sha256"] == read(BASE / "lock.json")["protocol_sha256"]
    assert result["frozen_archive_qualified_cases"] == sum(result["options_per_case_histogram"].values()) == 69
    capacity = {key: value["optimum_claim_families"] for key, value in result["capacities"].items()}
    assert capacity == {
        "selected_host_page_claim_exclusive": 49,
        "all_reported_host_page_and_claim_exclusive": 43,
        "selected_page_claim_exclusive_host_reuse": 53,
        "selected_host_page_claim_exclusive_without_largest_exact_family": 48,
        "require_distinct_transitive_host_component": 2,
    }
    assert all(value["optimum_claim_families"] == value["independent_integer_milp_bound"]
               for value in result["capacities"].values())
    chosen = result["primary_optimal_witness_without_names"]
    classes = result["primary_upper_bound_conflict_classes_without_names"]
    options = {item["committed_projection_ordinal"] for item in chosen}
    assert len(chosen) == len(options) == len(classes) == 49
    assert all(len(options.intersection(group)) == 1 for group in classes)
    assert sorted(i for group in classes for i in group) == list(range(result["unique_packing_options"]))
    assert len({item["claim_partition_ordinal"] for item in chosen}) == 49
    for source_key in ("host", "page"):
        slots = [entry[f"slot_{role}_{source_key}_ordinal"] for entry in chosen for role in ("a", "b")]
        assert len(set(slots)) == 98
    removed = result["one_host_removed"]
    assert sum(removed["optimum_claim_loss_counts"].values()) == result["selected_source_candidate_hosts"]
    assert removed["essential_hosts"] == 54
    assert result["passes_preregistered_eight_family_gate"]
    fixtures()
    print("Anonymous AVeriTeC lower and upper certificate structures and generated fixtures verified.")


if __name__ == "__main__":
    main()
