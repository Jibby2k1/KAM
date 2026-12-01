#!/usr/bin/env python3
"""Aggregate-only signed synopsis qualification on frozen fit/development roles."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import gzip
from itertools import combinations
import json
import lzma
from pathlib import Path
import re
import unicodedata


PHASES = ("fit", "development")
INDEX = "main/binary-amd64/Packages.xz"
CAPTURE_FIELDS = re.compile(rb"^(Architecture|Package|Version|Source|Description):[ \t]([^\r\n]*)$", re.M)
SOURCE = re.compile(rb"([a-z0-9][a-z0-9+.\-]+)(?: \(([^() ]+)\))?")
WORDS = re.compile(r"\w+")
MATERIALIZATION_SHA = "6fbe7545a1c9eaf2863a1f78e989f04e0bf09850e54af5b06e90d7799af5bf9e"
READBACK_SHA = "4f12fd17751ff17deb9f6aad902187213ed0d57d7de85e892b4c7cdd3a931355"
SIDECAR_SHA = "dd6c6a4c905b72dab14489b315871c7492b7f19b84dc5e642ab60fcb9d08be16"
SIDECAR_REPLAY_SHA = "65ed1c68cea45249233c021280c6ccb13f91c5bd96a38ad705c6b00791a62633"
PUBLIC_PIN_SHA = "024fedf386c80536089a363d81e891d34acc6fcccaccffc97c7a540dedd80799"
WITNESS_SHA = "b51d0c4a46d39e17a99d5330b67b85d0208160c7bc2ad925a6f9a1e266c78299"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def canonical_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("ascii")


def lexical_tokens(data):
    return tuple(WORDS.findall(unicodedata.normalize("NFKC", data.decode("utf-8")).casefold()))


def subsequence(words, clue):
    assert clue
    return any(words[i:i+len(clue)] == clue for i in range(len(words) - len(clue) + 1))


def meaningful_types(block):
    fields = CAPTURE_FIELDS.findall(block)
    result = dict(fields)
    if result.get(b"Architecture") != b"amd64":
        return None
    assert len(fields) == len(result) and all(name in result for name in (b"Package", b"Version"))
    return result


def scan(path, targets):
    owners, rows = {}, defaultdict(set)
    packages = set()
    with lzma.open(path, "rb") as stream:
        data = stream.read()
    for block in data.split(b"\n\n"):
        fields = meaningful_types(block)
        if fields is None:
            continue
        package = fields[b"Package"]
        packages.add(package)
        synopsis = fields.get(b"Description", b"")
        if synopsis:
            normalized = lexical_tokens(synopsis)
            if normalized:
                previous = owners.setdefault(normalized, package)
                if previous != package:
                    owners[normalized] = None
        if package in targets:
            found = SOURCE.fullmatch(fields.get(b"Source", package))
            assert found is not None
            source_name, source_version = found.groups()
            version = fields[b"Version"]
            rows[package].add((version, source_name, source_version or version, synopsis))
    admitted = {}
    for package, variants in rows.items():
        if len(variants) != 1:
            continue
        version, source, source_version, synopsis = next(iter(variants))
        words = lexical_tokens(synopsis)
        admitted[package] = version, source, source_version, synopsis, owners.get(words) == package
    return admitted, len(packages), len(owners)


def extract_roster(root, release, plan):
    cases = {}
    for phase in PHASES:
        file = root / f"{phase}-inputs.jsonl.gz"
        fit = release["materialization"]["cohorts"][phase]
        assert checksum(file) == fit["input_receipt_sha256"]
        times = plan["plan_time_groups"][phase]
        blocks = {sha256(canonical_json((phase, left, right))).hexdigest(): (left, right)
                  for left,right in zip(times, times[1:])}
        local, stream_hash = {}, sha256()
        with gzip.open(file, "rb") as stream:
            for raw in stream:
                stream_hash.update(raw)
                row = json.loads(raw)
                assert canonical_json(row) + b"\n" == raw
                key = row["common_query"]
                block = row["publication_block_id"]
                assert key[1:] == ["sid", "main", "amd64", "Version"] and block in blocks
                previous = [version for address,version in row["common_prefill"] if address == key]
                assert len(previous) == 1
                action, checked_key, new = row["view_intervention"]["current"]
                assert action == "put" and checked_key == key and new != previous[0]
                case = row["case_id"]
                assert case not in local
                local[case] = (key[0].encode("ascii"), previous[0].encode("ascii"), new.encode("ascii"), block, *blocks[block])
        pin = release["serialized_stream_commitments"][f"{phase}_inputs"]
        assert stream_hash.hexdigest() == pin["canonical_jsonl_sha256"]
        assert len(local) == pin["records"] == fit["cases"]
        cases[phase] = local
    return cases


def synopsis_gate(cases, catalogs, minima):
    eligible, aggregates = {}, {}
    for phase, rows in cases.items():
        counts = Counter({key: 0 for key in ("package_name_token_leak", "source_name_token_leak",
                                             "binary_version_literal_leak", "source_version_literal_leak")})
        accepted, source_names = {}, set()
        strict, digit_free = 0, 0
        for case, (package, old, new, block, left, right) in rows.items():
            before = catalogs[left].get(package)
            after = catalogs[right].get(package)
            assert before is not None and after is not None
            assert (before[0], after[0]) == (old, new)
            counts["exact_signed_version_join"] += 1
            _, before_source, before_source_version, early, early_unique = before
            _, after_source, after_source_version, late, late_unique = after
            if before_source != after_source:
                continue
            counts["stable_raw_source_of_joined_rows"] += 1
            if not early or not late:
                continue
            counts["nonempty_synopsis_both_days"] += 1
            if early != late:
                continue
            counts["byte_identical_synopsis"] += 1
            if not early_unique or not late_unique:
                continue
            counts["unique_normalized_synopsis_both_catalogs"] += 1
            words = lexical_tokens(early)
            if len(words) < 4:
                continue
            counts["meets_four_word_minimum"] += 1
            folded = unicodedata.normalize("NFKC", early.decode("utf-8")).casefold()
            leaks = {
                "package_name_token_leak": subsequence(words, lexical_tokens(package)),
                "source_name_token_leak": subsequence(words, lexical_tokens(before_source)),
                "binary_version_literal_leak": any(v.decode("ascii").casefold() in folded for v in (old, new)),
                "source_version_literal_leak": any(v.decode("ascii").casefold() in folded for v in (before_source_version, after_source_version)),
            }
            counts.update(name for name, value in leaks.items() if value)
            if any(leaks.values()):
                continue
            accepted[case] = block
            source_names.add(before_source)
            strict += all(name.decode("ascii").casefold() not in folded for name in (package, before_source))
            digit_free += not any(char.isdigit() for char in folded)
        eligible[phase] = accepted
        counts["eligible_under_registered_lexical_gate"] = len(accepted)
        aggregates[phase] = {"counts": dict(counts), "eligible_publication_blocks": len(set(accepted.values())),
                             "stronger_no_name_substring_count": strict, "digit_free_count": digit_free,
                             "distinct_raw_source_names": len(source_names), "registered_component_minimum": minima[phase]}
    return eligible, aggregates


def component_count(rows):
    parent = {case: case for case in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    seen = {}
    for case, row in rows.items():
        keys = [("group", row[field]) for field in ("target_group_id", "sham_group_id")]
        keys.append(("block", row["publication_block_id"]))
        for key in keys:
            owner = seen.setdefault(key, case)
            parent[find(case)] = find(owner)
    return len({find(case) for case in rows})


def endpoint_disjoint(cases, eligible, witness, effective):
    ends = {block: frozenset((effective[left], effective[right])) for case, (_, _, _, block, left, right) in cases.items()
            if case in eligible}
    gains = Counter(eligible[case] for case in witness)
    maximum_blocks, best_weight, best_weight_block_count = 0, 0, 0
    for count in range(len(ends) + 1):
        for candidate in combinations(ends, count):
            flattened = [day for group in candidate for day in ends[group]]
            if len(flattened) != 2 * count or len(set(flattened)) != len(flattened):
                continue
            maximum_blocks = max(maximum_blocks, count)
            weight = sum(gains[block] for block in candidate)
            if (weight, count) > (best_weight, best_weight_block_count):
                best_weight, best_weight_block_count = weight, count
    return {"maximum_blocks_with_no_common_effective_capture": maximum_blocks,
            "maximum_registered_role_disjoint_cases_without_shared_capture": best_weight,
            "publication_blocks_in_max_weight_solution": best_weight_block_count}


def verify_scorer_receipts(path, replay, released, qualified):
    manifest = path / "aggregate-receipt.json"
    assert checksum(manifest) == SIDECAR_SHA
    receipt = read(manifest)
    assert receipt["protocol"] == "kam-ld06-debian-scorer-only-dependency-rejoin-v1"
    assert receipt["registered_group_witness_sha256"] == WITNESS_SHA and set(receipt["phases"]) == set(PHASES)
    evidence = replay / "replay-verification.json"
    assert checksum(evidence) == SIDECAR_REPLAY_SHA
    flag = read(evidence)
    assert flag["verified"] and flag["stage"] == "materialization" and flag["public_pins_sha256"] == PUBLIC_PIN_SHA
    materialized = replay / "fit-development/aggregate-receipt.json"
    assert checksum(materialized) == receipt["replayed_materialization_receipt_sha256"]
    restore = read(materialized)
    assert restore["registered_source_receipt_sha256"] == qualified
    assert restore["registered_source_group_witness_sha256"] == WITNESS_SHA
    for phase in PHASES:
        stream_path = replay / "fit-development" / f"{phase}-inputs.jsonl.gz"
        assert checksum(stream_path) == restore["cohorts"][phase]["input_receipt_sha256"]
        expected = released["serialized_stream_commitments"][f"{phase}_inputs"]
        h, count = sha256(), 0
        with gzip.open(stream_path, "rb") as stream:
            for line in stream:
                h.update(line)
                count += 1
        assert h.hexdigest() == expected["canonical_jsonl_sha256"] and count == expected["records"]
    return receipt


def combine_verified_components(path, receipt, cases, eligible, report, effective):
    group_sets = {}
    for phase in PHASES:
        pin = receipt["phases"][phase]
        file = path / f"{phase}-scorer-sidecar.jsonl.gz"
        assert checksum(file) == pin["sidecar_sha256"]
        observed, joined, witness, witness_roles = set(), {}, set(), set()
        with gzip.open(file, "rb") as stream:
            for line in stream:
                row = json.loads(line)
                case = row["case_id"]
                assert case in cases[phase] and case not in observed
                assert row["publication_block_id"] == cases[phase][case][3]
                observed.add(case)
                if row["registered_role_disjoint_witness_member"]:
                    roles = {row["target_group_id"], row["sham_group_id"]}
                    assert len(roles) == 2 and not roles & witness_roles
                    witness_roles.update(roles)
                    witness.add(case)
                if case in eligible[phase]:
                    joined[case] = row
        assert len(observed) == len(cases[phase]) == pin["joined_case_count"]
        assert len(witness) == pin["joined_role_family_disjoint_witness_count"]
        assert len(witness_roles) == pin["role_family_disjoint_witness_group_count"]
        assert len(joined) == len(eligible[phase])
        selected_witness = witness.intersection(joined)
        target = {row["target_group_id"] for row in joined.values()}
        donor = {row["sham_group_id"] for row in joined.values()}
        group_sets[phase] = target, donor
        minima = report[phase]["registered_component_minimum"]
        conservative = len({row["conservative_component_id"] for row in joined.values()})
        independent = endpoint_disjoint(cases[phase], eligible[phase], selected_witness, effective)
        report[phase]["verified_components"] = {
            "eligible_distinct_coalesced_target_groups": len(target), "eligible_distinct_coalesced_sham_groups": len(donor),
            "target_sham_role_group_overlap_within_phase": len(target & donor),
            "registered_role_disjoint_witnesses_eligible": len(selected_witness),
            "eligible_role_disjoint_witness_publication_blocks": len({joined[case]["publication_block_id"] for case in selected_witness}),
            "induced_target_sham_or_block_components": component_count(joined),
            "inherited_conservative_components_covering_eligible_rows": conservative,
            "coalesced_target_and_sham_minima_pass": min(len(target), len(donor)) >= minima,
            "registered_role_disjoint_witness_minimum_pass": len(selected_witness) >= minima,
            "conservative_cluster_minimum_pass": conservative >= minima,
            "nonoverlapping_effective_capture_check": independent,
            "nonoverlapping_capture_witness_minimum_pass": independent["maximum_registered_role_disjoint_cases_without_shared_capture"] >= minima,
        }
    fit_target, fit_sham = group_sets["fit"]
    dev_target, dev_sham = group_sets["development"]
    across_groups = (fit_target | fit_sham) & (dev_target | dev_sham)
    assert not across_groups
    return {"scorer_aggregate_sha256": SIDECAR_SHA, "canonical_fit_development_input_commitments_rechecked": True,
            "cross_phase_target_groups_shared": len(fit_target & dev_target),
            "cross_phase_any_target_or_sham_groups_shared": len(across_groups)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("archives", "materialized", "public-receipt", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--sidecar", type=Path, help="optional verified scorer-only fit/development sidecar directory")
    p.add_argument("--sidecar-replay", type=Path, help="verified replay used to build the optional sidecar")
    args = p.parse_args()
    if not __debug__:
        p.error("verification requires active assertions")
    if (args.sidecar is None) != (args.sidecar_replay is None):
        p.error("the scorer sidecar and its verified replay must be supplied together")
    archive = args.archives
    plan_file = archive / "plan.json"
    signed_file = archive / "snapshots/signed-budget.json"
    ledger_file = archive / "bounded-fetch-ledger.json"
    source_file = archive / "main-qualification.json"
    plan, signed, ledger, source = map(read, (plan_file, signed_file, ledger_file, source_file))
    release = read(args.public_receipt)
    assert release["materialization_receipt_sha256"] == checksum(args.materialized / "aggregate-receipt.json") == MATERIALIZATION_SHA
    assert release["independent_readback_receipt_sha256"] == checksum(args.materialized / "readback-receipt.json") == READBACK_SHA
    registered = release["registered_source_qualification"]
    public_source = args.public_receipt.parent / Path(registered["path"]).name
    assert registered["sha256"] == checksum(public_source)
    evidence = read(public_source)["immutable_evidence_sha256"]
    assert evidence["main-qualification.json"] == checksum(source_file)
    assert evidence["signed-budget.json"] == source["signed_budget_sha256"] == ledger["signed_budget_sha256"] == checksum(signed_file)
    assert source["plan_sha256"] == signed["plan_sha256"] == checksum(plan_file)
    assert evidence["bounded-fetch-ledger.json"] == source["ledger_sha256"] == checksum(ledger_file) and signed["budget_passed"]
    scorer_receipt = (verify_scorer_receipts(args.sidecar, args.sidecar_replay, release, checksum(source_file))
                      if args.sidecar is not None else None)
    cases = extract_roster(args.materialized, release, plan)
    target_sets = defaultdict(set)
    for rows in cases.values():
        for package, _, _, _, left, right in rows.values():
            target_sets[left].add(package)
            target_sets[right].add(package)
    allowed_days = {day for phase in PHASES for day in plan["plan_time_groups"][phase]}
    assert set(target_sets) <= allowed_days and not (set(target_sets) & set(plan["plan_time_groups"]["evaluation"]))
    signed_days = {row["requested_import"]: row for row in signed["releases"]
                   if row["requested_import"] in allowed_days and row["codename"] == "sid"}
    catalogs, stats = {}, []
    for day, targets in sorted(target_sets.items()):
        pin = signed_days[day]["indexes"][INDEX]
        path = archive / "indexes" / (pin["sha256"] + ".xz")
        assert ledger["verified"][pin["sha256"]]["ok"] and path.stat().st_size == pin["bytes"]
        assert checksum(path) == pin["sha256"]
        catalogs[day], n_packages, n_cues = scan(path, targets)
        stats.append((n_packages, n_cues))
    eligible, report = synopsis_gate(cases, catalogs, plan["minimum_components"])
    component_link = None
    if args.sidecar is not None:
        effective = {day: row["effective_import"] for day,row in signed_days.items()}
        component_link = combine_verified_components(args.sidecar, scorer_receipt, cases, eligible, report, effective)
    aggregate = {"protocol": "kam-debian-frozen-roster-signed-synopsis-v1",
                 "source_sha256": checksum(Path(__file__)),
                 "registered_materialization_sha256": MATERIALIZATION_SHA, "signed_budget_sha256": checksum(signed_file),
                 "eligible_phases": report, "selected_signed_catalogs_verified": len(stats),
                 "catalog_distinct_package_count_range": [min(s[0] for s in stats), max(s[0] for s in stats)],
                 "catalog_normalized_cue_count_range": [min(s[1] for s in stats), max(s[1] for s in stats)],
                 "holdout_catalogs_opened": 0, "scorer_sidecar_used": args.sidecar is not None,
                 "scorer_aggregate_and_overlap": component_link,
                 "scope": "Only frozen fit/development targets. Counts show normalized literal surface uniqueness within each signed amd64 catalog and the stated leakage filters."}
    with args.output.open("x") as output:
        output.write(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
