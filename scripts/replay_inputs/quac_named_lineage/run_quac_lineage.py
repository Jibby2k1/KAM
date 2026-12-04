#!/usr/bin/env python3
"""Authenticate a named QuAC lineage stage and produce counts and private references."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


SHA = re.compile(r"[a-f0-9]{64}\Z", flags=re.ASCII)
MANIFEST_LINE = re.compile(r"([a-f0-9]{64})  ([A-Za-z0-9_./-]+)\n", flags=re.ASCII)
QUAC_SOURCE = "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378"
QUAC_BYTES = 8_929_167
PROSPECT = "f296fc6d8d5bbd6474bd97e256112f1070e0d48941a3d86a7214ee4616582ef0"
ANCESTOR_STUDY = "kam-quac-complete-prefix-source-preflight-v1"
REPEAT = "441b6d13162d032d7eecf70006936940fd66fc83b6878c484c54ddcd45f41a5d"
COMPLETE = "5e8824c51dba4d763693616ca6bbe9950b814380f9a5e1ddd843e7e1c76803e1"
OLD_NQ_SAFE = "46807215fad368efa05cb27ad4eb0ecfa25202a46ad53ab0dc5549619f56ad8f"
OLD_NQ_LEDGER = "15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b"
MAVEN_SAFE = "7edc56c58a4d0399239334aed7ae9164c2ff3235ae7a83fad96e15b12dba80b9"
MAVEN_LEDGER = "5ddc06412662125b79cba244b1ad3bfa63f8f9864cf1906e70ca904359f484d9"
ORIGINAL = {"sections": 1000, "inherited_groups": 721,
            "selected_components_by_tier": {"adjacent": 671, "intervening": 36}}
FLOOR = 200
REVIEW_PER_STRATUM = 12
UNTOUCHED_READER_MINIMUM = 24
STRATA = ("strong", "complement")
RECEIPT_ROOT = "receipts"
NQ_NAMES = (
    "blind", "cached-readers", "full-context-calibration", "full-context-transfer", "native-calibration",
    "native-layout", "native-test", "position-anchor", "question-prior", "question-window", "wide-probe",
    "witness-edit", "witness-relocation",
)
STAGE_MEMBERS = frozenset((
    "PROTOCOL.md", "ancestor-protocol.md", "lineage.sbatch", "run_quac_lineage.py", "quac_lineage.py",
    "quac_prefix_preflight.py", "history_inventory.py", "source_components.py", "run_source_census.py",
    "fresh_nq_geometry.py", "train_annotation.py", "census_maven.py",
    "e515/README.md", "e515/PROSPECTIVE_E515.md", "e515/census_e515.py", "e515/capture_e515.py",
    "e515/fixture_e515.py", "e515/generated.safe.json", "e515/SHA256SUMS",
    "e518/PROSPECTIVE_E518.md", "e518/REVIEW_BRIEF_E518.md", "e518/README.md", "e518/history_e518.py",
    "e518/fixture_e518.py", "e518/GENERATED_E518.safe.json", "e518/E518_STAGE.sha256",
    *(f"receipts/{name}.safe.json" for name in ("e515-capture", "e515-capacity", "e518-common-history",
                                               "repeat", "complete-prefix", "nq-24", "maven-history")),
    *(f"nq-manifests/nq-{name}-manifest.json" for name in NQ_NAMES),
))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()


def digest(payload):
    return sha256(payload).hexdigest()


def check_directory(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(), "noncanonical-directory")
    info = path.stat()
    require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700, "owner-directory-mode")


def check_path(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "noncanonical-file")


def file_hash(path):
    check_path(path)
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def declared_stage(payload):
    text = payload.decode("ascii")
    rows = {}
    for line in text.splitlines(keepends=True):
        match = MANIFEST_LINE.fullmatch(line)
        require(match is not None, "stage-manifest-format")
        pin, name = match.groups()
        require(name in STAGE_MEMBERS and name not in rows, "unexpected-or-duplicated-stage-member")
        rows[name] = pin
    require(set(rows) == STAGE_MEMBERS, "stage-manifest-roster")
    return rows


def verify_stage(stage, stage_pin, prospect_pin):
    check_directory(stage)
    require(type(stage_pin) is str and SHA.fullmatch(stage_pin) and prospect_pin == PROSPECT,
            "missing-stage-or-prospect-pin")
    manifest = stage / "SOURCE.sha256"
    check_path(manifest)
    require(0 < manifest.stat().st_size <= 15_000, "stage-manifest-size")
    payload = manifest.read_bytes()
    require(digest(payload) == stage_pin, "stage-manifest-sha256")
    entries = declared_stage(payload)
    require(entries["PROTOCOL.md"] == prospect_pin, "prospect-sha256")
    expected_names = defaultdict(set)
    for name in (*entries, "SOURCE.sha256"):
        path = Path(name)
        expected_names[path.parent].add(path.name)
        if path.parent != Path("."):
            expected_names[Path(".")].add(path.parent.name)
    for relative, names in expected_names.items():
        directory = stage / relative
        require(directory.resolve(strict=True) == directory and directory.is_dir() and
                {item.name for item in directory.iterdir()} == names, "unlisted-stage-content")
    for name, pin in entries.items():
        require(file_hash(stage / name) == pin, "stage-member-sha256")


def validate_prior_public(nq, maven):
    require(nq["study"] == "kam-nq-fresh-publisher-train-hf-parquet-source-v1"
            and nq["status"] == "provisional_capacity_pass" and nq["first_passing_prefix"] == 24
            and nq["source_container"] == "official_hf_default_train_parquet"
            and nq["history_ledger_sha256"] == OLD_NQ_LEDGER
            and all(nq[key] is False for key in ("model_run", "mechanism_or_score_used", "worker_tokens_materialized",
                                                 "provisional_membership_sealed")), "wrong-safe-nq-authority")
    require(maven["study"] == "kam-maven-arg-history-projection-v1" and maven["owner_history_sha256"] == MAVEN_LEDGER
            and all(maven[key] is False for key in ("model_run", "source_rows_exported",
                                                     "fingerprints_exported_in_safe_receipt", "held_maven_opened")),
            "wrong-safe-maven-authority")


def validate_quac_counts(preflight, repeat, complete, binding):
    preflight.require_repeat_gate(repeat, binding)
    fixed = {**binding, "repeat_receipt_sha256": REPEAT}
    require(set(complete) == set(fixed) | {"counts", "status"} and
            all(complete[key] == value for key, value in fixed.items()), "wrong-complete-prefix-authority")
    require(repeat["counts"]["components_with_witness_pair"] == 0 and
            complete["status"] == "complete-prefix-provisional-source-floor-met" and
            complete["counts"]["components_with_witness_pair"] == 707 and
            complete["counts"]["selected_component_tier_counts"] == ORIGINAL["selected_components_by_tier"],
            "wrong-parent-source-branch-or-counts")


def public_authorities(stage, lineage, preflight):
    receipts = stage / RECEIPT_ROOT
    args = SimpleNamespace(phase="complete-prefix", protocol_sha256=preflight.PROTOCOL_SHA256,
                           e515_stage=stage / "e515", e518_stage=stage / "e518",
                           e515_capture=receipts / "e515-capture.safe.json",
                           e515_capacity=receipts / "e515-capacity.safe.json",
                           e518_receipt=receipts / "e518-common-history.safe.json")
    old, history, capacity, previous = preflight.authenticate_ancestors(args)
    require(old.SHA256 == QUAC_SOURCE and old.SIZE == QUAC_BYTES
            and capacity["physical_sections"] == 1000 and capacity["turns"] == 7354
            and capacity["article_or_duplicate_body_groups"] == ORIGINAL["inherited_groups"],
            "wrong-publisher-source-geometry")
    preflight.checked_file(stage / "ancestor-protocol.md", preflight.PROTOCOL_SHA256, 200_000)
    repeat = lineage.signed_json(receipts / "repeat.safe.json", REPEAT, 64_000)
    complete = lineage.signed_json(receipts / "complete-prefix.safe.json", COMPLETE, 64_000)
    validate_quac_counts(preflight, repeat, complete, preflight.receipt_base(args, old, history))
    nq = lineage.signed_json(receipts / "nq-24.safe.json", OLD_NQ_SAFE, 1_000_000)
    maven = lineage.signed_json(receipts / "maven-history.safe.json", MAVEN_SAFE, 1_000_000)
    validate_prior_public(nq, maven)
    return old, history, capacity, previous, repeat, complete


def check_owner_file(path):
    check_path(path)
    check_directory(path.parent)
    info = path.stat()
    require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600, "owner-input-file-mode")


def source_archive(path, old, preflight):
    check_owner_file(path)
    return json.loads(preflight.checked_file(path, QUAC_SOURCE, QUAC_BYTES, exact=old.SIZE))


def source_binding(stage_pin, protocol_pin, preflight, old_history):
    return {"stage_sha256": stage_pin, "protocol_sha256": protocol_pin, "source_role": "publisher_validation",
            "source_sha256": QUAC_SOURCE, "source_bytes": QUAC_BYTES,
            "ancestor_protocol_sha256": preflight.PROTOCOL_SHA256, "repeat_receipt_sha256": REPEAT,
            "complete_prefix_receipt_sha256": COMPLETE, "e515_stage_sha256": preflight.E515_MANIFEST,
            "e518_stage_sha256": preflight.E518_MANIFEST, "e515_capture_sha256": old_history.PARENT_CAPTURE,
            "e515_capacity_sha256": old_history.PARENT_CAPACITY, "e518_receipt_sha256": preflight.E518_RECEIPT,
            "nq_safe_sha256": OLD_NQ_SAFE, "nq_typed_ledger_sha256": OLD_NQ_LEDGER,
            "maven_safe_sha256": MAVEN_SAFE, "maven_history_ledger_sha256": MAVEN_LEDGER}


def private_references(sections, original, analysis, source_sha):
    members = defaultdict(list)
    for index, section in enumerate(sections):
        members[section.group].append(index)
    retained_expected = tuple(row for row in original if not analysis.reasons_by_group[sections[row.sections[0]].group])
    require(retained_expected == analysis.retained, "retained-reference-replacement-or-order")
    rows, original_counts = [], Counter()
    for candidate in original:
        i, j = candidate.sections
        require(i == j and type(candidate.turns) is tuple and len(candidate.turns) == 2
                and all(type(x) is int for x in candidate.turns)
                and 0 <= candidate.turns[0] < candidate.turns[1] < len(sections[i].questions)
                and (candidate.tier == "adjacent") == (candidate.turns[1] == candidate.turns[0] + 1)
                and candidate.legacy_geometry in ("ordinary", "strong", "outside"), "missing-frozen-pair-identity")
        first, second = candidate.turns
        original_priority = digest(json.dumps([ANCESTOR_STUDY, i, first, i, second], sort_keys=True,
                                              separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode())
        require(candidate.priority[1].hex() == original_priority, "frozen-pair-priority-does-not-resolve")
        if candidate.turns == (0, 1):
            original_counts["strong" if candidate.legacy_geometry == "strong" else "complement"] += 1
        group = sections[i].group
        if analysis.reasons_by_group[group]:
            continue
        component = digest(canonical(["kam-quac-e515-component-v1", source_sha, group, members[group]]))
        rows.append({"group": group, "component": component, "section": i, "turns": list(candidate.turns),
                     "tier": candidate.tier, "legacy_geometry": candidate.legacy_geometry,
                     "priority_sha256": candidate.priority[1].hex()})
    return rows, digest(canonical([section.group for section in sections])), original_counts


def first_two_summary(rows, original_counts):
    counts = Counter("strong" if row["legacy_geometry"] == "strong" else "complement"
                     for row in rows if row["turns"] == [0, 1] and row["tier"] == "adjacent")
    by_stratum = {key: counts[key] for key in STRATA}
    draw_available = min(counts[key] for key in STRATA) >= REVIEW_PER_STRATUM
    reserve = {key: counts[key] - REVIEW_PER_STRATUM for key in STRATA} if draw_available else None
    return {"original_adjacent_first_two_by_legacy_stratum": {key: original_counts[key] for key in STRATA},
            "retained_adjacent_first_two_by_legacy_stratum": by_stratum, "would_allow_12_per_stratum": draw_available,
            "counts_after_hypothetical_12_per_stratum": reserve,
            "would_leave_24_more_untouched": None if reserve is None else sum(reserve.values()) >= UNTOUCHED_READER_MINIMUM,
            "reviewer_or_reserve_roster_selected": False}


def release(sections, candidate_rows, analysis, binding, coverage, *, job_id):
    rows, partition, original_counts = private_references(sections, candidate_rows, analysis, binding["source_sha256"])
    safe = {"study": "kam-quac-named-lineage-census-v1", "job_id": job_id, "lineage": binding, "coverage": coverage,
            "counts": analysis.safe, "first_two_capacity": first_two_summary(rows, original_counts),
            "retained_components": len(rows),
            "decision": "retained-source-floor-met" if len(rows) >= FLOOR else "retained-source-floor-missed",
            "source_floor": FLOOR, "selected_representatives_preserved": True, "reviewer_material_issued": False,
            "new_nq_roles_opened": False, "model_or_outcome_accessed": False, "native_quac_test_opened": False}
    private = {"study": "kam-quac-named-lineage-retained-v1", "lineage": binding, "counts_sha256": digest(canonical(safe)),
               "partition_sha256": partition, "rows": rows}
    safe["retained_private_sha256"] = digest(canonical(private))
    return safe, private


def write_atomic_owner_result(output_parent, job_id, safe, private):
    check_directory(output_parent)
    output = output_parent / f"lineage-{job_id}"
    require(not output.exists() and not output.is_symlink(), "immutable-output-exists")
    with TemporaryDirectory(prefix=".lineage-", dir=output_parent) as name:
        temp = Path(name)
        completed = temp / "complete"
        completed.mkdir(mode=0o700)
        for filename, obj in (("retained.private.json", private), ("lineage.safe.json", safe)):
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(completed / filename, flags, 0o600), "wb") as handle:
                handle.write(canonical(obj))
                handle.flush()
                os.fsync(handle.fileno())
        # A simultaneous complete writer leaves a nonempty destination and cannot be replaced.
        os.rename(completed, output)
    return digest(canonical(safe))


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("stage", "source", "nq-ledger", "maven-ledger", "output-parent"):
        parser.add_argument(f"--{key}", type=Path, required=key == "stage")
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--job-id")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    inputs = (args.source, args.nq_ledger, args.maven_ledger, args.output_parent, args.job_id)
    require(all(item is None for item in inputs) if args.verify_only else all(item is not None for item in inputs),
            "ambiguous-stage-or-execution-mode")
    verify_stage(args.stage, args.stage_sha256, args.protocol_sha256)
    sys.path.insert(0, str(args.stage))
    import quac_lineage as lineage
    import quac_prefix_preflight as preflight

    old, historical, capacity, previous, repeat, complete = public_authorities(args.stage, lineage, preflight)
    if args.verify_only:
        from history_inventory import trusted_reservations

        _, _, counts = trusted_reservations(args.stage / "nq-manifests")
        nq_safe = lineage.signed_json(args.stage / RECEIPT_ROOT / "nq-24.safe.json", OLD_NQ_SAFE, 1_000_000)
        require(counts == nq_safe["historical_nq"], "safe-nq-registry-replay-drift")
        print("stage verified without opening owner source or private histories")
        return
    require(re.fullmatch(r"[1-9][0-9]*", args.job_id, flags=re.ASCII), "invalid-owner-job-id")
    for path in (args.source, args.nq_ledger, args.maven_ledger):
        check_owner_file(path)
    check_directory(args.output_parent)
    archive = source_archive(args.source, old, preflight)
    preflight.parent_parity(archive, old, historical, capacity, previous)
    native = preflight.dialogues(archive, old)
    require(preflight.repeat_counts(native, old.normalized) == repeat["counts"], "original-repeat-replay-drift")
    sections, candidates = lineage.from_complete_prefix(archive, native, old, preflight, complete["counts"])
    receipts = args.stage / RECEIPT_ROOT
    history, coverage = lineage.admit_history(nq_manifests=args.stage / "nq-manifests", nq_safe_path=receipts / "nq-24.safe.json",
                                             nq_ledger_path=args.nq_ledger, maven_safe_path=receipts / "maven-history.safe.json",
                                             maven_ledger_path=args.maven_ledger)
    result = lineage.audit(sections, candidates, history, expected_original=ORIGINAL)
    binding = source_binding(args.stage_sha256, args.protocol_sha256, preflight, historical)
    safe, private = release(sections, candidates, result, binding, coverage, job_id=args.job_id)
    print(write_atomic_owner_result(args.output_parent, args.job_id, safe, private))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        # Keep paths, possible source text and guessable identity values out of Slurm logs.
        raise SystemExit("QuAC lineage stage stopped during input admission or exact replay") from None
