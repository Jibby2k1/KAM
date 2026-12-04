"""Generated fixtures for the QuAC lineage operator's intake and publication."""

from dataclasses import replace
from pathlib import Path
import json
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import quac_lineage as lineage
import run_quac_lineage as operator
from fixture_quac_lineage import rejects
from source_components import Reservation, article_keys


def staged_toy(root):
    stage = root / "stage"
    stage.mkdir(mode=0o700)
    for key in operator.STAGE_MEMBERS:
        member = stage / key
        member.parent.mkdir(exist_ok=True)
        member.write_text(f"invented {key}\n")
    lines = "".join(f"{operator.file_hash(stage / name)}  {name}\n" for name in sorted(operator.STAGE_MEMBERS))
    manifest = stage / "SOURCE.sha256"
    manifest.write_text(lines)
    stage_pin, protocol = operator.file_hash(manifest), operator.file_hash(stage / "PROTOCOL.md")
    with patch.object(operator, "PROSPECT", protocol):
        operator.verify_stage(stage, stage_pin, protocol)
        rejects(lambda: operator.verify_stage(stage, stage_pin, "a" * 64), "prospect-pin")
        rejects(lambda: operator.verify_stage(stage, "a" * 64, protocol), "manifest-sha256")
        outsider = root / "other-owner-file"
        outsider.write_text("invented private body")
        malicious = f"{operator.file_hash(outsider)}  ../other-owner-file\n"
        rejects(lambda: operator.declared_stage((lines + malicious).encode()), "unexpected-or-duplicated")
        rejects(lambda: operator.declared_stage(lines.encode() + lines.splitlines(keepends=True)[0].encode()), "duplicated")
        extra = stage / "unchecked.py"
        extra.write_text("unexpected import")
        rejects(lambda: operator.verify_stage(stage, stage_pin, protocol), "unlisted-stage-content")
        extra.unlink()
        (stage / "nq-manifests/nq-native-test-manifest.json").write_text("modified")
        rejects(lambda: operator.verify_stage(stage, stage_pin, protocol), "stage-member-sha256")
        stage.chmod(0o750)
        rejects(lambda: operator.verify_stage(stage, stage_pin, protocol), "owner-directory-mode")


def metadata_toy():
    nq = {"study": "kam-nq-fresh-publisher-train-hf-parquet-source-v1", "status": "provisional_capacity_pass",
          "first_passing_prefix": 24, "source_container": "official_hf_default_train_parquet",
          "history_ledger_sha256": operator.OLD_NQ_LEDGER, "model_run": False, "mechanism_or_score_used": False,
          "worker_tokens_materialized": False, "provisional_membership_sealed": False}
    mav = {"study": "kam-maven-arg-history-projection-v1", "owner_history_sha256": operator.MAVEN_LEDGER,
           "model_run": False, "source_rows_exported": False, "fingerprints_exported_in_safe_receipt": False,
           "held_maven_opened": False}
    operator.validate_prior_public(nq, mav)
    rejects(lambda: operator.validate_prior_public({**nq, "worker_tokens_materialized": 0}, mav), "safe-nq")
    rejects(lambda: operator.validate_prior_public({**nq, "first_passing_prefix": 6}, mav), "safe-nq")
    rejects(lambda: operator.validate_prior_public(nq, {**mav, "held_maven_opened": True}), "safe-maven")


def publication_toy(root, repo):
    leaf = repo / "scripts/replay_inputs"
    sys.path.insert(0, str(leaf / "quac_complete_prefix"))
    import fixture_quac_prefix_preflight as original_fixture
    import quac_prefix_preflight as preflight
    import tarfile

    program = leaf / "quac_span_capacity/E515_SOURCE.tar.gz"
    with tarfile.open(program, "r:gz") as archive:
        old_code = archive.extractfile("census_e515.py").read()
    old = preflight.verified_module("_quac_lineage_operator_old_fixture", old_code, program)
    invented = original_fixture.check_counts(old)
    native = preflight.dialogues(invented, old)
    counts = preflight.complete_prefix_counts(native, old.normalized)
    sections, candidates = lineage.from_complete_prefix(invented, native, old, preflight, counts)
    assert len(candidates) == 1 and candidates[0].turns == (0, 1)
    bank = {"title": set(), "body": set(), "passage": set()}
    clean = lineage.History.create((), bank)
    analysis = lineage.audit(sections, candidates, clean)
    invented_bytes = operator.canonical(invented)
    source_pin = operator.digest(invented_bytes)
    approved_source = root / "invented-validation.json"
    approved_source.write_bytes(invented_bytes)
    approved_source.chmod(0o600)
    old_shape = SimpleNamespace(SIZE=len(invented_bytes))
    with patch.object(operator, "QUAC_SOURCE", source_pin), patch.object(operator, "QUAC_BYTES", len(invented_bytes)):
        assert operator.source_archive(approved_source, old_shape, preflight) == invented
        approved_source.chmod(0o644)
        rejects(lambda: operator.source_archive(approved_source, old_shape, preflight), "file-mode")
        approved_source.chmod(0o600)
        approved_source.write_bytes(invented_bytes.replace(b"Example", b"Changed", 1))
        rejects(lambda: operator.source_archive(approved_source, old_shape, preflight), "sha256-mismatch")
    binding = {"source_sha256": source_pin}
    safe, private = operator.release(sections, candidates, analysis, binding, {}, job_id="55")
    ref, = private["rows"]
    assert ref["turns"] == [0, 1] and ref["legacy_geometry"] == candidates[0].legacy_geometry
    assert ref["priority_sha256"] == candidates[0].priority[1].hex()
    assert ref["section"] == candidates[0].sections[0] and ref["group"] == sections[ref["section"]].group
    assert set(ref) == {"group", "component", "section", "turns", "tier", "legacy_geometry", "priority_sha256"}
    assert set(private) == {"study", "lineage", "counts_sha256", "partition_sha256", "rows"}
    assert set(safe) == {"study", "job_id", "lineage", "coverage", "counts", "first_two_capacity", "retained_components",
                         "decision", "source_floor", "selected_representatives_preserved", "reviewer_material_issued",
                         "new_nq_roles_opened", "model_or_outcome_accessed", "native_quac_test_opened",
                         "retained_private_sha256"}
    assert safe["decision"] == "retained-source-floor-missed" and safe["retained_components"] == 1
    assert sum(safe["first_two_capacity"]["retained_adjacent_first_two_by_legacy_stratum"].values()) == 1
    assert safe["retained_private_sha256"] == operator.digest(operator.canonical(private))
    assert private["counts_sha256"] == operator.digest(operator.canonical({k: v for k, v in safe.items()
                                                                            if k != "retained_private_sha256"}))
    assert "Example article" not in json.dumps(private) and ref["component"] not in json.dumps(safe)
    forged = (replace(candidates[0], turns=(0, 2)),)
    rejects(lambda: operator.release(sections, candidates, replace(analysis, retained=forged), binding, {}, job_id="55"),
            "retained-reference-replacement")
    forged = (replace(candidates[0], priority=(0, b"\x00" * 32)),)
    rejects(lambda: operator.release(sections, forged, replace(analysis, retained=forged), binding, {}, job_id="55"),
            "priority-does-not-resolve")
    historical = lineage.History.create((Reservation("invented", article_keys(page="Example article")),), bank)
    blocked = lineage.audit(sections, candidates, historical)
    stop, stop_private = operator.release(sections, candidates, blocked, binding, {}, job_id="56")
    assert not stop_private["rows"] and stop["retained_components"] == 0
    assert sum(stop["first_two_capacity"]["original_adjacent_first_two_by_legacy_stratum"].values()) == 1
    assert sum(stop["first_two_capacity"]["retained_adjacent_first_two_by_legacy_stratum"].values()) == 0
    assert stop["first_two_capacity"]["would_leave_24_more_untouched"] is None

    result = root / "lineage-55"
    assert operator.write_atomic_owner_result(root, "55", safe, private) == operator.file_hash(result / "lineage.safe.json")
    assert {path.name for path in result.iterdir()} == {"lineage.safe.json", "retained.private.json"}
    assert stat.S_IMODE(result.stat().st_mode) == 0o700
    for path in result.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads((result / "retained.private.json").read_bytes()) == private
    rejects(lambda: operator.write_atomic_owner_result(root, "55", safe, private), "immutable-output-exists")

    repeat = {"phase": "repeat", "counts": {"components_with_witness_pair": 0},
              "status": "repeat-below-provisional-source-floor"}
    complete = {"phase": "complete-prefix", "repeat_receipt_sha256": operator.REPEAT,
                "counts": {"components_with_witness_pair": 707,
                           "selected_component_tier_counts": operator.ORIGINAL["selected_components_by_tier"]},
                "status": "complete-prefix-provisional-source-floor-met"}
    operator.validate_quac_counts(preflight, repeat, complete, {"phase": "complete-prefix"})
    rejects(lambda: operator.validate_quac_counts(preflight, repeat, {**complete, "status": "wrong"},
                                                  {"phase": "complete-prefix"}), "source-branch")


def reserve_toy():
    def row(strong):
        return {"legacy_geometry": "strong" if strong else "outside", "tier": "adjacent", "turns": [0, 1]}

    original = {"strong": 29, "complement": 29}
    reserve = operator.first_two_summary([row(True)] * 24 + [row(False)] * 24, original)
    assert reserve["would_allow_12_per_stratum"] is True and reserve["would_leave_24_more_untouched"] is True
    assert reserve["counts_after_hypothetical_12_per_stratum"] == {"strong": 12, "complement": 12}
    asymmetric = operator.first_two_summary([row(True)] * 12 + [row(False)] * 13, original)
    assert asymmetric["would_allow_12_per_stratum"] is True and asymmetric["would_leave_24_more_untouched"] is False


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        staged_toy(root)
        publication_toy(root, Path(sys.argv[1]))
    metadata_toy()
    reserve_toy()
    print("Generated lineage operator stage, publication and capacity fixtures passed.")
