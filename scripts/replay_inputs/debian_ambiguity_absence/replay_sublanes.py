#!/usr/bin/env python3
"""Recheck the exact registered receipt and summarize its predefined sublanes."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import audit as frozen


RUNNER = "821f633c75bac4c32f309f121c3925ea7449bdeb211f22df4b60e73d5c2fda65"
ORIGINAL = "1df6944b42f835354fbb1c6620007cc501a6c4175186ed26611c9c2795443378"


def capture_ordinal_sequences(cache, protocol):
    plan = frozen.checked_json(cache / "plan.json", protocol["catalog_plan_sha256"])
    signed = frozen.checked_json(cache / "snapshots/signed-budget.json", protocol["signed_budget_sha256"])
    days = plan["plan_time_groups"]["development"]
    releases = {(row["requested_import"], row["codename"]): row for row in signed["releases"]
                if row["requested_import"] in days and row["codename"] in frozen.CODES}
    captures = [(releases[left,"sid"]["effective_import"], releases[right,"sid"]["effective_import"])
                for left,right in zip(days, days[1:])]
    ordinal_sequences = {}
    for code in frozen.CODES:
        ordinal_sequences[code] = {}
        for key in ("inrelease_sha256", frozen.PACKAGES, frozen.SOURCES):
            by_hash = {}
            for day in days:
                row = releases[day,code]
                digest = row[key] if key in row else row["indexes"][key]["sha256"]
                position = by_hash.setdefault(digest, len(by_hash))
                ordinal_sequences[code].setdefault(key, []).append(position)
    independent = []
    for a,b in combinations(range(len(captures)),2):
        if not set(captures[a]) & set(captures[b]):
            nonoverlap = all(not set(seq[a:a+2]) & set(seq[b:b+2]) for seq in ordinal_sequences["trixie"].values())
            independent.append({"blocks": [a,b], "alternate_signed_envelopes_and_index_bytes_disjoint": nonoverlap})
    return captures, ordinal_sequences, independent


def replay(args):
    assert frozen.digest(Path(frozen.__file__)) == RUNNER
    baseline = frozen.checked_json(args.original, ORIGINAL)
    plan = frozen.checked_json(Path(frozen.__file__).parent / "protocol.json", frozen.PLAN_DIGEST)
    captures, ordinals, byte_independence = capture_ordinal_sequences(args.catalogs, plan)
    replay_rows = defaultdict(list)
    launch = frozen.classify

    def collect(block, primary, alternate, grouping, tokenize, subsequence):
        recovered, flags = launch(block, primary, alternate, grouping, tokenize, subsequence)
        left, right = primary
        for cue, owners in left.literal_providers.items():
            if len(owners) < 2 or owners != right.literal_providers.get(cue):
                continue
            if any(p not in left.typed or p not in right.typed or left.typed[p].source != right.typed[p].source for p in owners):
                continue
            families = tuple(sorted({grouping.find(left.typed[p].source) for p in owners}))
            if len(families) < 2:
                continue
            sources = tuple(sorted({left.typed[p].source for p in owners}))
            replay_rows["standalone_literal_unversioned_core"].append(frozen.Row(
                "provides_collision", block, tokenize(cue.encode("ascii")), (cue,), tuple(sorted(owners)), sources, families))
        for grade in ("core", "strict"):
            for row in recovered["provides_collision"][grade]:
                cue, = row.exact_cue
                if set(row.packages) == left.literal_providers.get(cue) == right.literal_providers.get(cue):
                    replay_rows[f"all_full_members_literally_unversioned_{grade}"].append(row)
        alternate_groups = {grouping.find(source) for date in alternate for source, _ in date.source_keys}
        replay_rows["strict_exact_absence_plus_no_family_in_alternate_Sources"].extend(
            row for row in recovered["alternate_typed_absence"]["strict"] if not set(row.families) & alternate_groups)
        return recovered, flags

    with TemporaryDirectory(prefix="kam-debian-ambiguity-verify-") as work:
        replay_output = Path(work) / "replay.json"
        frozen.classify = collect
        try:
            frozen.main(argparse.Namespace(catalogs=args.catalogs, repo=args.repo, output=replay_output))
        finally:
            frozen.classify = launch
        assert replay_output.read_bytes() == args.original.read_bytes()

    subtotals = {name: frozen.summarize(rows, captures) for name,rows in replay_rows.items()}
    sources = {"standalone_literal_unversioned_core": ("provides_collision", "standalone_stable_literal_unversioned_collision_cues"),
               "all_full_members_literally_unversioned_core": ("provides_collision", "core_all_members_declared_unversioned_on_both_dates"),
               "all_full_members_literally_unversioned_strict": ("provides_collision", "strict_two_literal_unversioned_declarations_on_both_dates"),
               "strict_exact_absence_plus_no_family_in_alternate_Sources": ("alternate_typed_absence", "strict_family_absent_from_both_alt_Source_indexes")}
    assert set(subtotals) == set(sources)
    for name, (lane, key) in sources.items():
        assert subtotals[name]["per_block"] == [row.get(key,0) for row in baseline["per_class"][lane]["supporting_flags_per_block"]]
    return {"scope": "Aggregate-only exact private replay with descriptive counts for predefined sublanes.",
            "original_receipt_exact_byte_match": True, "original_receipt_sha256": ORIGINAL,
            "registered_development_capacity_gate": baseline["witness"]["prospective_development_capacity_gate"],
            "signed_envelope_and_index_ordinal_sequences": ordinals, "alternate_bytes_disjoint_by_capture_pair": byte_independence,
            "descriptive_sublanes": subtotals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("catalogs", "repo", "original", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("replay requires active assertions")
    result = replay(args)
    with args.output.open("x") as out:
        out.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
