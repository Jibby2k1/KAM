"""Verify the exact safe E373 aggregates and recompute their reported counts."""
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


EXPECTED = {
    "l4": ("53820768", "0ea3ebf05de2acc78310bd53e2b00f5b4e082a89b38dc4122d8706089a6ecc6b", 21),
    "rtx": ("53820770", "be3e8fca6bf04820d21af850fb0fd43dcac5ec76b67804caaebcee1840dc04c7", 9),
}
PROTOCOL = "f62c14460fee5eeae7f4429868ff8e9122b7a260b7c496f459eca0e0cd47100d"
LEDGER = "846098050a81e9d41235a79abcae1bd23b0b2acd9049cccb2b073317e738132e"
CHOICES = (2, 3, 4)
BATCHES = (1, 2, 8, 16)
PANELS = ("original", "fresh")
LANES = ("stock_full", "contiguous_candidates", "zero_padded_128")
MODES = ("on_initial", "off", "on_restored")
FAMILIES = tuple((name, scale) for name in ("factorized", "random") for scale in (0.125, 1.0, 2.0, 8.0)) + tuple(
    (name, 1.0) for name in ("zero", "signed_zero", "one_coordinate", "two_coordinate_cancellation", "dyadic_small_margin"))
ROW_KEYS = {"panel", "choice_count", "batch", "family", "scale", "contrasts",
            "in_mode_repeats_exact", "original_E355_on_signature_exact"}
VALUE_COUNTS = ("compared_values", "raw_BF16_bit_mismatch_count", "numeric_mismatch_count",
                "signed_zero_only_mismatch_count")
ORDER_COUNTS = ("canonical_winner_changes", "top_tie_presence_changes", "top_argmax_set_changes")
ALL_LABELS = {
    *(f"vs_untouched_full_on/{mode}/{lane}" for mode in MODES for lane in LANES),
    *(f"same_width_off_vs_on/{lane}" for lane in LANES),
    *(f"same_width_on_replay/{lane}" for lane in LANES),
    f"within_off/{LANES[1]}_vs_{LANES[0]}", f"within_off/{LANES[2]}_vs_{LANES[0]}",
    f"within_off/{LANES[2]}_vs_{LANES[1]}",
}


def digest(data):
    return sha256(data).hexdigest()


def authenticate(path, expected):
    with path.open("rb") as stream:
        raw = stream.read((5 << 20) + 1)
    assert len(raw) <= 5 << 20 and digest(raw) == expected
    return json.loads(raw)


def rollup(rows):
    aggregate = {}
    for row in rows:
        assert set(row) == ROW_KEYS and set(row["contrasts"]) == ALL_LABELS
        for name, x in row["contrasts"].items():
            assert set(x) == {*VALUE_COUNTS, "orders", "maximum_absolute_delta"}
            assert x["compared_values"] == row["choice_count"] * row["batch"]
            assert all(type(x[key]) is int and 0 <= x[key] <= x["compared_values"] for key in VALUE_COUNTS)
            assert x["raw_BF16_bit_mismatch_count"] == x["numeric_mismatch_count"] + x["signed_zero_only_mismatch_count"]
            assert set(x["orders"]) == {"original", "reversed"}
            peak = x["maximum_absolute_delta"]
            assert isfinite(peak) and peak >= 0 and (peak > 0) == (x["numeric_mismatch_count"] > 0)
            entry = aggregate.setdefault(name, defaultdict(int))
            for key in VALUE_COUNTS:
                entry[key] += x[key]
            entry["maximum_absolute_delta"] = max(entry["maximum_absolute_delta"], peak)
            for order, count in x["orders"].items():
                assert all(type(n) is int and 0 <= n <= row["batch"] for n in count.values())
                assert set(count) == set(ORDER_COUNTS)
                for key in ORDER_COUNTS:
                    entry[f"{order}/{key}"] += count[key]
            assert all(x["orders"]["original"][key] == x["orders"]["reversed"][key] for key in ORDER_COUNTS[1:])
    return {name: dict(val) for name, val in aggregate.items()}


def summarize(root, tag, scheduler):
    job, file_pin, elapsed = EXPECTED[tag]
    leaf = root / f"{tag}-v1.safe.json"
    source = authenticate(leaf, file_pin)
    assert source["study"] == "kam-e373-BF16-reduction-projection-isolation-v1"
    assert source["protocol_sha256"] == PROTOCOL
    assert source["generated_only"] and source["only_authentic_native_output_head_decoded"]
    assert not any(source[key] for key in ("raw_generated_states_or_logits_exported", "operator_latency_measured",
                                          "benchmarks_labels_and_native_activations_opened", "fp32_assay_included"))
    assert source["runtime"]["device"] == tag and source["runtime"]["reduction_sequence_verified"] == [True, False, True]
    assert source["parent_E355"]["count_ledger_sha256"] == LEDGER
    assert source["parent_E355"]["current_on_exact_count_ledger_cells"] == 156
    assert source["parent_E355"]["eligible_original_cells"] == 156
    assert source["input"]["original_seed"] == 355071 and source["input"]["fresh_seed"] == 373113
    assert tuple(tuple(value) for value in source["input"]["families"]) == FAMILIES
    rows = source["case_count_only_contrasts"]
    assert [(r["panel"], r["choice_count"], r["batch"], r["family"], r["scale"]) for r in rows] == [
        (panel, k, b, name, scale) for panel in PANELS for k in CHOICES for b in BATCHES for name, scale in FAMILIES]
    assert all(r["in_mode_repeats_exact"] == dict.fromkeys(MODES, True) for r in rows)
    assert all(r["original_E355_on_signature_exact"] is (True if r["panel"] == "original" else None) for r in rows)

    totals = rollup(rows)
    assert totals == source["pooled_contrasts"]
    assert all(x["compared_values"] == 6318 for x in totals.values())
    for panel in PANELS:
        assert rollup(r for r in rows if r["panel"] == panel) == source["panel_contrasts"][panel]
    assert all(totals[f"same_width_on_replay/{lane}"]["raw_BF16_bit_mismatch_count"] == 0 for lane in LANES)
    assert totals["same_width_off_vs_on/stock_full"]["raw_BF16_bit_mismatch_count"] == 0
    assert source["decision"]["scoped_numerical_mechanism_replay_complete"]
    assert not any(source["decision"]["alternative_off_generated_all_bit_candidates_for_separate_native_study"].values())
    assert source["resource"]["allocator_high_water_limit"] == 4 * 1024**3
    assert source["resource"]["application_wall_s"] <= source["resource"]["application_wall_limit_s"] == 480

    def select(mode, lane):
        key = f"vs_untouched_full_on/{mode}/{lane}"
        return {**totals[key],
                "by_generated_panel_bit_mismatches": {panel: source["panel_contrasts"][panel][key]
                                                      ["raw_BF16_bit_mismatch_count"] for panel in PANELS}}

    remaining = []
    for row in rows:
        r = row["contrasts"]["vs_untouched_full_on/off/contiguous_candidates"]
        if r["raw_BF16_bit_mismatch_count"]:
            remaining.append({key: row[key] for key in ("panel", "choice_count", "batch", "family", "scale")} | {
                "bit_mismatch_count": r["raw_BF16_bit_mismatch_count"],
                "maximum_absolute_delta": r["maximum_absolute_delta"],
            })
    sched = scheduler[job]
    assert sched[1:4] == ["COMPLETED", "0:0", str(elapsed)] and "gres/gpu=1" in sched[4]
    assert sched[6] == "joel.harley"
    return {
        "job": job, "safe_aggregate_sha256": file_pin, "safe_aggregate_bytes": leaf.stat().st_size,
        "raw_BF16_match_required": True, "identified_reference_or_replay_drift": False,
        "registered_exact_restricted_gate_passed": False,
        "scheduled_elapsed_s": elapsed, "scheduled_partition": sched[5], "scheduled_account": sched[6],
        "row_comparisons_per_display_order": 2106, "values_per_contrast": 6318,
        "original_E355_case_ledger_rows_replayed": 156,
        "full_off": select("off", LANES[0]), "compact_on": select("on_initial", LANES[1]),
        "padded_on": select("on_initial", LANES[2]), "compact_off": select("off", LANES[1]),
        "padded_off": select("off", LANES[2]),
        "compact_off_vs_padded_off": totals["within_off/zero_padded_128_vs_contiguous_candidates"],
        "residual_generated_case_strata": remaining,
        "application_and_allocator_scope": source["resource"],
    }


def main():
    root = Path(__file__).resolve().parent
    raw = (root / "scheduler.safe.txt").read_bytes()
    parsed = [line.split("|") for line in raw.decode("ascii").splitlines()]
    assert len(parsed) == 2 and all(len(row) == 7 for row in parsed)
    schedule = {row[0]: row for row in parsed}
    result = {"study": "kam-e373-independent-safe-aggregate-recheck-v1", "raw_rows_and_weights_opened": False,
              "exact_per_case_pool_recomputed": True, "all_312_registered_cases_each_device": True,
              "scheduler_receipt_sha256": digest(raw),
              "devices": {tag: summarize(root, tag, schedule) for tag in EXPECTED}}
    assert result["devices"]["l4"]["residual_generated_case_strata"] == result["devices"]["rtx"]["residual_generated_case_strata"]
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
