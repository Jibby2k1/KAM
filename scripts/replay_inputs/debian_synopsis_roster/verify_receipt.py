#!/usr/bin/env python3
"""Verify the synopsis aggregate and optional private canonical fit/dev inputs."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/general_benchmarks_evidence_loss"
RECEIPT_SHA = "a80e09f3a562f4ce78aec47ba5ac7b13dcda49a5cb4a03e039a5dd186ce73dfa"
RUNNER_SHA = "914d1ec6a08f97a5f4d5e6808593db42f9c34d5b51266be30bee617b52653b44"
PUBLIC_MATERIALIZATION_SHA = "551ca513c427cbd4a915f099329cceaf2dde70b4c32dff802337daead5ba921b"
PUBLIC_SOURCE_SHA = "16cea9afecc1c16f0c93b9acaf209192405fb53dca2cd3d0290c6e7a38b0cba9"
PHASES = ("fit", "development")
FORBIDDEN_FIELDS = {"case_id", "target_group_id", "sham_group_id", "publication_block_id", "synopsis", "source_row"}


def digest(data):
    return sha256(data).hexdigest()


def verify_safe_shape(value):
    if isinstance(value, dict):
        for field, child in value.items():
            assert field not in FORBIDDEN_FIELDS
            if isinstance(child, str):
                assert field in {"protocol", "scope"} or re.fullmatch("[0-9a-f]{64}", child)
            else:
                verify_safe_shape(child)
    elif isinstance(value, list):
        assert all(type(item) is int for item in value)
    else:
        assert value is None or isinstance(value, (int, bool))


def canonical_streams(root, pins):
    for phase in PHASES:
        accumulator, total = sha256(), 0
        with gzip.open(root / f"{phase}-inputs.jsonl.gz", "rb") as stream:
            for line in stream:
                expected = json.dumps(json.loads(line), separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("ascii")
                assert line == expected + b"\n"
                accumulator.update(line)
                total += 1
        lock = pins[f"{phase}_inputs"]
        assert total == lock["records"] and accumulator.hexdigest() == lock["canonical_jsonl_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-inputs", type=Path, action="append", default=[],
                        help="private input folder containing the two fit/development gzip streams")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    archive = (RESULTS / "ld-debian-synopsis-roster-summary.json").read_bytes()
    assert digest(archive) == RECEIPT_SHA
    result = json.loads(archive)
    assert digest((HERE / "roster_synopsis.py").read_bytes()) == result["source_sha256"] == RUNNER_SHA
    verify_safe_shape(result)
    assert result["holdout_catalogs_opened"] == 0 and result["scorer_sidecar_used"]
    publication_materialization = (RESULTS / "ld-debian-snapshot-fit-development-materialization.json").read_bytes()
    assert digest(publication_materialization) == PUBLIC_MATERIALIZATION_SHA
    release = json.loads(publication_materialization)
    assert result["registered_materialization_sha256"] == release["materialization_receipt_sha256"]
    publication = (RESULTS / "ld-debian-snapshot-main-source-expansion.json").read_bytes()
    assert digest(publication) == release["registered_source_qualification"]["sha256"] == PUBLIC_SOURCE_SHA
    assert result["signed_budget_sha256"] == json.loads(publication)["immutable_evidence_sha256"]["signed-budget.json"]
    assert result["scorer_aggregate_and_overlap"]["canonical_fit_development_input_commitments_rechecked"]
    assert result["scorer_aggregate_and_overlap"]["cross_phase_any_target_or_sham_groups_shared"] == 0
    assert set(result["eligible_phases"]) == set(PHASES)
    pins = release["serialized_stream_commitments"]
    for phase in PHASES:
        metrics = result["eligible_phases"][phase]
        counts = metrics["counts"]
        assert counts["exact_signed_version_join"] == pins[f"{phase}_inputs"]["records"]
        assert (counts["eligible_under_registered_lexical_gate"] <= counts["meets_four_word_minimum"] <=
                counts["unique_normalized_synopsis_both_catalogs"] <= counts["byte_identical_synopsis"])
        groups = metrics["verified_components"]
        assert groups["registered_role_disjoint_witness_minimum_pass"] == (
            groups["registered_role_disjoint_witnesses_eligible"] >= metrics["registered_component_minimum"])
        stricter = groups["nonoverlapping_effective_capture_check"]["maximum_registered_role_disjoint_cases_without_shared_capture"]
        assert groups["nonoverlapping_capture_witness_minimum_pass"] == (stricter >= metrics["registered_component_minimum"])
        assert groups["conservative_cluster_minimum_pass"] == (
            groups["inherited_conservative_components_covering_eligible_rows"] >= metrics["registered_component_minimum"])
    for directory in args.canonical_inputs:
        canonical_streams(directory, pins)
    print(f"Verified public source and aggregate pins plus canonical fit/development streams in {len(args.canonical_inputs)} private paths.")


if __name__ == "__main__":
    main()
