#!/usr/bin/env python3
"""Check published late replication files, source gate recovery and paired counts."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-gtr-late-metadata-replication.json"
ORIGINAL="debian_metadata_last_pair"
MERGE="debian_metadata_last_pair_identical_merge"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    manifest=read(ROOT/"publication-manifest.json")
    assert manifest["byte_exact_score_readback"]
    for file,pin in manifest["published_file_sha256"].items():
        assert digest(ROOT/file)==pin
    assert digest(RESULT)==manifest["aggregate_sha256"]
    original=read(ROOT/ORIGINAL/"run-lock.json")
    merged=read(ROOT/MERGE/"run-lock.json")
    repair=merged.pop("identical_projection_merge")
    assert merged==original and repair["rank_recipe_and_measurements_unchanged"]
    for filename,pin in repair["original_signed_development_files_or_receipts"].items():
        assert digest(ROOT/ORIGINAL/filename)==pin
    assert repair["merge_script_sha256"]==digest(ROOT/MERGE/"replay_merge.py")
    stop=read(ROOT/ORIGINAL/"gate-stop.json")
    assert not stop["rank_command_started"] and not stop["new_blind_projections_or_label_files_written"]
    diagnosis=read(ROOT/ORIGINAL/"source-gate-diagnosis.json")
    assert diagnosis["authorized_identical_projection_merge"] and diagnosis["no_ranks_or_targets_read"]
    assert diagnosis["diagnostic_script_sha256"]==digest(ROOT/ORIGINAL/"diagnose_stanzas.py")
    captures=diagnosis["catalogs"]
    for row in captures:
        assert row["repeated_stanzas_beyond_first"]==row["repeated_stanzas_identical_full_projection"]
        assert row["distinct_packages_with_allowed_conflict"]==row["first_last_projection_map_differences"]==0
        assert row["first_projection_map_sha256"]==row["last_projection_map_sha256"]
    assert [row["repeated_stanzas_beyond_first"] for row in captures]==[13,17]
    result=read(RESULT)
    seal=read(ROOT/MERGE/"rank-seal.json")
    verify=read(ROOT/MERGE/"verification.json")
    assert verify["verified"] and verify["original_lock_preserved"]
    assert result["rank_sha256"]==seal["rank_sha256"]==verify["rank_sha256"]
    assert result["lock_sha256"]==seal["lock_sha256"]==digest(ROOT/MERGE/"run-lock.json")
    assert result["authenticated_acquisition_sha256"]==digest(ROOT/ORIGINAL/"acquisition-receipt.json")
    assert result["source_qualification_sha256"]==digest(ROOT/MERGE/"source-qualification.json")
    assert result["exact_verbatim_registry_at_both_dates"]==190
    assert result["natural_evaluation_opened"]==result["models_trained"]==0
    for name,n in (("all_role_purged",190),("strict_registered_role_family_witness",36)):
        report=result[name]
        assert report["pairs"]==n
        for measures in report["metrics"].values():
            for depths in measures.values():
                for row in depths.values():
                    paired=row["paired"]
                    assert sum(paired.values())==n
                    assert row["synopsis"]["joint"]==paired.get("both",0)+paired.get("loss",0)
                    assert row["metadata"]["joint"]==paired.get("both",0)+paired.get("rescue",0)
    print("Late replication, identical-source recovery, and paired aggregate verified.")


if __name__=="__main__":
    assert __debug__
    main()
