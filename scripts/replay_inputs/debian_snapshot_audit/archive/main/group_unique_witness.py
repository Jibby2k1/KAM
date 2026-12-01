"""Assess unique-source witnesses without changing the frozen matching or its gate."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep

from audit_main import Indexes, changes_for, group_shams, read_budget
from fetch_release import PLAN_SHA256, ROOT


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def greedy_witness(candidates):
    used, witness = set(), []
    by_block = sorted(candidates, key=lambda block: (len(candidates[block]), block))
    for block in by_block:
        pair = next((pair for pair in sorted(candidates[block]) if not set(pair) & used), None)
        if pair is not None:
            witness.append((block, pair))
            used.update(pair)
    covered_on_first_pass = len({block for block, _ in witness})
    for block, groups in sorted(candidates.items()):
        for pair in sorted(groups):
            if not set(pair) & used:
                witness.append((block, pair))
                used.update(pair)
    assert len(used) == 2 * len(witness)
    assert all(set(pair) & used for groups in candidates.values() for pair in groups)
    return used, {
        "group_disjoint_case_witnesses": len(witness),
        "publication_blocks_with_witness": len({block for block, _ in witness}),
        "publication_blocks_covered_in_first_pass": covered_on_first_pass,
        "groups_used_without_role_reuse": len(used),
    }


def main():
    full_path = ROOT / "main-qualification.json"
    releases, _, phases, _ = read_budget(False)
    index = Indexes(releases)
    reserved, witness_groups = set(), set()
    tallies, reconstruction = {}, {}
    for phase, captures in reversed(tuple(phases.items())):
        prior_targets, eligible_groups, donor_groups, target_groups = set(), set(), set(), set()
        group_edges = defaultdict(set)
        case_count = 0
        for left, right in zip(captures, captures[1:]):
            before, _, _ = index.state(left)
            after, _, _ = index.state(right)
            changes, pairs, _ = changes_for(before, after, prior_targets, index.components)
            active = {key: row for key, row in pairs.items() if row["source_group"] not in reserved}
            pool = {key: group for key, group in changes.items() if group not in reserved}
            matches = group_shams(active, pool)
            case_count += len(matches)
            eligible_groups.update(row["source_group"] for row in active.values())
            for key, donor in matches.items():
                source, sham = active[key]["source_group"], pool[donor]
                group_edges[left, right].add((source, sham))
                target_groups.add(source)
                donor_groups.add(sham)
        reconstruction[phase] = {
            "matched_sham_target_addresses": case_count,
            "sampled_blocks_with_matched_shams": len(group_edges),
            "distinct_coalesced_target_groups": len(target_groups),
            "distinct_coalesced_sham_groups": len(donor_groups),
        }
        assert not (target_groups | donor_groups) & reserved
        selected, tally = greedy_witness(group_edges)
        assert not selected & witness_groups
        witness_groups.update(selected)
        reserved.update(eligible_groups | donor_groups)
        tally["registered_match_addresses_crosschecked"] = case_count
        tally["registered_publication_blocks_crosschecked"] = len(group_edges)
        tallies[phase] = tally
    deadline = monotonic() + 55
    while not full_path.is_file():
        assert monotonic() < deadline, "registered primary receipt remains unfinished"
        sleep(2)
    full = json.loads(full_path.read_bytes())
    assert full["plan_sha256"] == PLAN_SHA256
    assert full["code_sha256"] == sha(Path(__file__).with_name("audit_main.py"))
    for phase, observed in reconstruction.items():
        assert all(value == full["cohorts"][phase][key] for key, value in observed.items())
    result = {
        "protocol": "kam-ld06-debian-main-group-unique-witness-v1",
        "plan_sha256": PLAN_SHA256,
        "registered_qualification_sha256": sha(full_path),
        "witness_script_sha256": sha(Path(__file__)),
        "scope": (
            "Sensitivity only. Preserve the registered target/donor pools and their phase exclusions. "
            "Select a deterministic inclusionwise maximal subset from their fixed matches, prioritizing "
            "publication-block coverage, with each coalesced group usable once across both roles."
        ),
        "registered_decision_unchanged": True,
        "source_groups_unique_across_all_roles_and_phases": True,
        "cohorts": tallies,
    }
    output = ROOT / "group-unique-witness.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
