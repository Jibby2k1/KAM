#!/usr/bin/env python3
"""Check the released nested retrospective, candidate ceilings and panel overlap arithmetic."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-metadata-cross-block-ceilings.json"
METHODS=("lexical","dense","hybrid")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    pins=read(ROOT/"publication-manifest.json")
    assert digest(RESULT)==pins["release_aggregate_sha256"]
    full=read(RESULT)
    result=full["retrospective"]
    replay=json.dumps(result,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode("ascii")+b"\n"
    assert sha256(replay).hexdigest()==full["retrospective_input_sha256"]==pins["exact_restricted_retro_readback_sha256"]
    assert digest(ROOT/"compare_sealed.py")==result["code_sha256"]==pins["compare_sealed_source_sha256"]
    overlap=result["cross_block_overlap"]
    assert overlap["intersection_cardinality"]["asof_candidate_ids"]==37230
    assert all(overlap["intersection_cardinality"][key]==0 for key in ("cases","effective_captures","normalized_body","target_ids"))
    assert overlap["shared_first_block_target_or_sham_families"]==0
    limits=full["deterministic_singleton_bound"]["by_block"]
    for name,panel in result["blocks"].items():
        n=panel["pairs"]
        counts=overlap["by_set_cardinality"][name]
        bound=limits[name]
        assert counts["cases"]==counts["target_ids"]==bound["pairs"]==bound["distinct_associated_targets_with_same_identity_both_dates"]==n
        assert bound["max_correct_singleton_pairs"]==bound["distinct_normalized_body_cues"]==counts["normalized_body"]<=n
        for k,entries in panel["candidate_union"].items():
            wide=entries["all_six_lists"]["recall_counts"]["joint"]
            assert max(r["recall_counts"]["joint"] for r in entries.values())==wide<=n
            for report in entries.values():
                row=report["recall_counts"]
                assert row["joint"]==row["any_one_whole_arm_joint"]+row["needs_mixing_at_different_dates"]
                width=report["actual_width"]
                assert int(k)<=width["min"]<=width["median"]<=width["max"]<=width["maximum_theoretical"]
            matrix=panel["dense_hybrid_change_concordance"][k]["rows_are_dense_and_columns_hybrid"]
            assert sum(sum(row.values()) for row in matrix.values())==n
    assert result["new_ranking_or_model_execution"]==result["new_network_or_natural_evaluation_sources"]==0
    print("Published shortlist ceilings, overlap, and normalized-cue bound verified.")


if __name__=="__main__":
    assert __debug__
    main()
