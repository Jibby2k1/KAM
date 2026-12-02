"""Independently verify E236 aggregate denominators, bit counts and gates."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AGGREGATE = "0b42c8d9f6c80fbe385b9eada2cfb72ff30afbeeb357ad320d394d84f392a211"
MODEL_ORDER = ("0-untouched-pretrained", "731201-lower_lr_kl05-kam", "731201-lower_lr_kl05-dot")
COUNTS = {
    "batch_B8_to_B1": (95, (27, 28, 41)),
    "batch_B8_to_B16": (760, (261, 254, 335)),
    "full_only_assembly": (768, (768, 768, 768)),
    "row_placement_only": (768, (768, 768, 768)),
    "padding_width_only": (0, None),
}


def main():
    assert __debug__
    raw = (ROOT / "receipts" / "aggregate.json").read_bytes()
    assert sha256(raw).hexdigest() == AGGREGATE
    aggregate = json.loads(raw)
    assert aggregate["source_role_rows"] == 384 and aggregate["all_three_selected_models"]
    assert aggregate["original_historical_batch_count"] == 97 and aggregate["expected_full_B8_batches"] == 95
    assert set(aggregate["checkpoints"]) == set(MODEL_ORDER)
    report = {}
    for idx, tag in enumerate(MODEL_ORDER):
        record = aggregate["checkpoints"][tag]
        assert record["status"] == "sealed-complete"
        row = record["data"]
        assert not row["labels_or_directions_opened"] and not row["per_case_values_written"]
        assert row["complete_baseline_raw_comparison"]["exact_two_column_bitwise_matches"] == 768
        assert set(row["factor_outcomes"]) == set(COUNTS)
        for factor, (denom, exact) in COUNTS.items():
            v = row["factor_outcomes"][factor]["treated_views"]
            assert v["compared"] == denom and v["eligible"] == (denom > 0)
            if denom:
                assert v["exact_two_column_bitwise_matches"] == exact[idx]
                passes = v["decision_sign_or_tie_changes"] / denom <= .01 and v["max_classwise_nll_shift"] <= .05
                assert v["practical_threshold_passed"] is passes
            else:
                assert not v["practical_threshold_passed"]
        run = row["assembly_paired_resource"]
        host = run["timing"]["host"]
        assert run["candidate_label_columns_held_exact"] and run["work_units"] == 97
        assert run["material_safe_assembly_speedup"] is (host["p95_no_regression"]
                and host["paired_work_unit_conditional_95"][0] > .05)
        report[tag] = {"historical_exact_views": 768, "mask_only_host_saving": host["paired_median_saving"]}
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
