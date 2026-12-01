#!/usr/bin/env python3
"""Independently check the public snapshot bundle's schemas and immutable files."""
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
BUNDLE = Path(__file__).resolve().parent
PINS = "024fedf386c80536089a363d81e891d34acc6fcccaccffc97c7a540dedd80799"
HASH = re.compile(r"[0-9a-f]{64}")
TIME = re.compile(r"[0-9]{8}T[0-9]{6}Z")
RAW_FIELDS = {
    "answers", "common_prefill", "common_query", "common_suffix", "example_ids", "examples",
    "input_rows", "labels", "model_outcomes", "oracle_rows", "package_names", "payloads",
    "predictions", "questions", "raw_records", "raw_rows", "supervision", "target_values",
    "training_batches", "version_literals", "view_intervention",
}
ARRAYS = {
    "pilot": {
        "authentication.signed_release_and_index_pins",
        "authentication.signed_release_and_index_pins.[].signers",
        "pilot_plan.architectures",
        "pilot_plan.codenames",
        "pilot_plan.download_limits.only_archive_files",
        "pilot_plan.plan_time_groups.early",
        "pilot_plan.plan_time_groups.late",
        "pilot_plan.plan_time_groups.middle",
    },
    "main": {
        "authentication_and_acquisition.capture_import_and_signed_release_pins",
        "authentication_and_acquisition.capture_import_and_signed_release_pins.[].signers",
        "plan.architectures",
        "plan.codenames",
        "plan.index_paths",
        "plan.plan_time_groups.development",
        "plan.plan_time_groups.evaluation",
        "plan.plan_time_groups.fit",
    },
    "materialization": set(),
}


def read_pinned(path, digest):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == digest
    return json.loads(data)


def audit_shape(data, stage):
    encountered = set()

    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                assert key not in RAW_FIELDS, f"unsafe field at {path + (key,)}"
                visit(item, path + (key,))
        elif isinstance(value, list):
            label = ".".join(path)
            assert label in ARRAYS[stage], f"unexpected array at {label}"
            encountered.add(label)
            for item in value:
                visit(item, path + ("[]",))
        elif isinstance(value, str):
            assert len(value) <= 800
            assert not re.search(r"(?:^|\n)(?:Package|Version|Architecture):\s", value)
            assert "/Users/" not in value and "/blue/" not in value

    visit(data, ())
    assert encountered == ARRAYS[stage]


def signed_metadata(releases, count, indexes):
    assert len(releases) == count
    ordinary = {
        "codename", "effective_import", "indexes", "inrelease_sha256", "requested_import",
        "signed_release_date", "signed_valid_until", "signers", "verified_content_sha256",
    }
    for row in releases:
        assert set(row) in (ordinary, ordinary | {"signed_suite"})
        assert row["codename"] in {"sid", "trixie"}
        assert all(TIME.fullmatch(row[name]) for name in ("requested_import", "effective_import"))
        assert all(HASH.fullmatch(row[name]) for name in ("inrelease_sha256", "verified_content_sha256"))
        assert 1 <= len(row["signers"]) <= 4
        for signer in row["signers"]:
            assert set(signer) == {"primary_fingerprint", "verified_signer_key_id"}
            assert re.fullmatch(r"[0-9a-f]{40}", signer["primary_fingerprint"])
            assert re.fullmatch(r"[0-9a-f]{16}", signer["verified_signer_key_id"])
        assert set(row["indexes"]) == indexes
        for value in row["indexes"].values():
            assert set(value) == {"bytes", "sha256"} and HASH.fullmatch(value["sha256"])
            assert type(value["bytes"]) is int and 0 < value["bytes"] < 25_000_000


def scoped_materialization(result):
    observations = result["materialization"]
    readback = result["independent_readback"]
    assert set(observations["cohorts"]) == set(readback["cohorts"]) == {"fit", "development"}
    assert set(observations["source_component_protection"]) == {"fit", "development", "evaluation"}
    shape = {
        "protected_group_count", "protected_group_set_sha256", "registered_target_and_sham_group_count",
        "registered_target_and_sham_group_set_sha256",
    }
    for group in observations["source_component_protection"].values():
        assert set(group) == shape
        for name, value in group.items():
            assert HASH.fullmatch(value) if name.endswith("sha256") else type(value) is int
    expected_streams = {f"{phase}_{stream}" for phase in ("fit", "development") for stream in ("inputs", "oracles")}
    assert set(result["serialized_stream_commitments"]) == expected_streams
    for name, expectation in result["serialized_stream_commitments"].items():
        assert set(expectation) == {"canonical_jsonl_sha256", "records"}
        assert HASH.fullmatch(expectation["canonical_jsonl_sha256"])
        assert expectation["records"] == observations["cohorts"][name.split("_")[0]]["cases"]
    assert all(observations["gates"].values())


def compact_digest(value):
    compact = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    return sha256(compact.encode("ascii")).hexdigest()


def linked_execution_receipts(receipts, archive):
    for stage in ("pilot", "main"):
        for name, digest in receipts[stage]["verification_programs_sha256"].items():
            assert archive[f"{stage}/{name}"] == digest
    material = receipts["materialization"]
    assert compact_digest(material["materialization"]) == material["materialization_receipt_sha256"]
    assert compact_digest(material["independent_readback"]) == material["independent_readback_receipt_sha256"]
    assert material["materialization"]["materializer_sha256"] == archive["materialization/materialize.py"]
    assert material["independent_readback"]["readback_script_sha256"] == archive["materialization/readback.py"]
    assert material["independent_readback"]["materialization_receipt_sha256"] == material["materialization_receipt_sha256"]


def main():
    manifest = read_pinned(BUNDLE / "pins.json", PINS)
    expected = {
        key: read_pinned(ROOT / pin["path"], pin["sha256"])
        for key, pin in manifest["expected_public_receipts"].items()
    }
    for stage, result in expected.items():
        audit_shape(result, stage)
    pilot = expected["pilot"]["authentication"]["signed_release_and_index_pins"]
    main = expected["main"]["authentication_and_acquisition"]["capture_import_and_signed_release_pins"]
    signed_metadata(pilot, 18, {
        "contrib/binary-amd64/Packages.xz", "contrib/binary-arm64/Packages.xz", "contrib/source/Sources.xz",
    })
    signed_metadata(main, 46, {"main/binary-amd64/Packages.xz", "main/source/Sources.xz"})
    scoped_materialization(expected["materialization"])
    archive = BUNDLE / "archive"
    actual = {
        str(file.relative_to(archive)): sha256(file.read_bytes()).hexdigest()
        for file in archive.rglob("*") if file.is_file()
    }
    assert actual == manifest["archive_script_sha256"]
    linked_execution_receipts(expected, actual)
    assert all((archive / name).suffix in {".py", ".mjs", ".json"} for name in actual)
    assert all(b"/Users/" not in (archive / name).read_bytes() and b"/blue/" not in (archive / name).read_bytes()
               for name in actual)
    print(json.dumps({
        "protocol": "kam-debian-snapshot-aggregate-public-scope-check-v1",
        "pinned_public_receipts_checked": len(expected),
        "archived_execution_files_checked": len(actual),
        "archived_code_linked_to_registered_execution_receipts": True,
        "signed_metadata_pins_checked": len(pilot) + len(main),
        "raw_example_oracle_or_score_records_in_release": 0,
        "evaluation_materialization_artifacts_in_release": 0,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
