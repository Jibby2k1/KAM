#!/usr/bin/env python3
"""Check the typed film replay's public-safe aggregate without source rows."""

from hashlib import sha256
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent


def checked(path, digest):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError("locked bytes changed")
    return json.loads(blob) if path.suffix == ".json" else None


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    manifest = json.loads((BASE / "package-manifest.json").read_bytes())
    for name, digest in manifest["release_files_sha256"].items():
        checked(BASE / name, digest)
    agg = checked(BASE / "aggregate.json", manifest["release_files_sha256"]["aggregate.json"])
    require(agg["execution_lock_sha256"] == manifest["release_files_sha256"]["execution-lock.json"]
            and agg["exact_scope_gate"] and not agg["source_text_or_identity_emitted"]
            and not agg["fit_model_used"] and not agg["first_ever_public_clock_verified"],
            "replay scope changed")
    by_stratum = agg["counts"]
    expected = {
        "overall": (18, 12, 9, 4, {"known": 12, "ambiguous": 4, "unknown": 2}),
        "strict_1_to_2": (8, 4, 4, 4, {"known": 4, "ambiguous": 4, "unknown": 0}),
        "disjoint_stable_singleton": (8, 8, 4, 4, {"known": 8, "ambiguous": 0, "unknown": 0}),
        "scoped_external_unknown": (2, 0, 1, 1, {"known": 0, "ambiguous": 0, "unknown": 2}),
    }
    require(set(by_stratum) == set(expected) and agg["independent_scoped_unknown_checks"] == 1
            and agg["qualifying_groups"] == 4, "score strata or cohort changed")
    for label, (views, unique, aliases, groups, actions) in expected.items():
        for arm in by_stratum[label].values():
            require((arm["views"], arm["true_unique_views"], arm["unique_scoped_aliases"],
                     arm["contributing_scopes"]) == (views, unique, aliases, groups)
                    and {k: v["views"] for k, v in arm["action_by_true_class"].items()} == actions
                    and sum(actions.values()) == views == aliases * 2, "score denominators changed")
        online = by_stratum[label]["chronological_index"]
        require(online["exact_owner_sets"] == views and online["exact_unique_identity"] == unique
                and online["exact_paired_aliases"] == aliases and online["all_aliases_exact_in_scope"] == groups
                and {k: v["correct"] for k, v in online["action_by_true_class"].items()} == actions,
                "chronological exactness changed")
    transitions = by_stratum["strict_1_to_2"]
    for arm in ("early_frozen", "chronological_last_writer", "late_lookahead"):
        row = transitions[arm]
        future = arm == "late_lookahead"
        require(row["exact_owner_sets"] == 4 and row["exact_paired_aliases"] == 0
                and row["exact_unique_identity"] == (0 if future else 4)
                and row["action_by_true_class"]["ambiguous"]["correct"] == (4 if future else 0),
                "negative control changed")
    require(agg["publisher_cutoff_fences"] == {"excluded_unresolved_scopes": 1,
                "revision_at_or_before_cutoff": 20, "strictly_before_admissible_recorded_revision": 4}
            and agg["replay_ingest_fences"] == {"before_later_ingest_checked": 9, "before_later_ingest_exact": 9,
                "at_later_ingest_checked": 9, "at_later_ingest_exact": 9,
                "reversed_order_checked": 18, "reversed_order_exact": 18}, "ingest or source fences changed")
    print("Verified four changed aliases, four stable aliases, one scoped unknown and all chronological fences.")


if __name__ == "__main__":
    main()
