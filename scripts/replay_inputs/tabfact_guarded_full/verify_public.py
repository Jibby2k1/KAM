"""Verify E162 provenance and derive its engineering decision from aggregate counts."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
RECEIPTS = ROOT / "receipts"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def hash_records(p):
    return dict(row.split()[::-1] for row in p.read_text().splitlines())


def main():
    manifest = hash_records(ROOT / "SHA256SUMS")
    paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert paths - {"SHA256SUMS"} == set(manifest)
    assert all(digest(ROOT / tag) == want for tag, want in manifest.items())
    assert all(digest(SOURCE / tag) == want for tag, want in hash_records(SOURCE / "SOURCES.sha256").items())
    assert all(digest(RECEIPTS / tag) == want for tag, want in hash_records(RECEIPTS / "remote-sha256.txt").items())
    got = read(RECEIPTS / "summary.json")
    terminal = read(RECEIPTS / "terminal.json")
    geometry = read(SOURCE / "geometry-receipt.json")
    calibration = read(SOURCE / "commissioning-decision.json")
    accounting = (RECEIPTS / "accounting.txt").read_text()
    assert accounting.startswith("53730869|COMPLETED|00:03:50|joel.harley|0:0|")
    assert "gres/gpu=1" in accounting
    assert terminal["status"] == "sealed-complete" and terminal["fresh_held_scored_completely"]
    assert terminal["aggregate_sha256"] == digest(RECEIPTS / "summary.json")
    assert got["gpu_plan_sha256"] == digest(SOURCE / "gpu-plan.json")
    assert got["generated_canary_sha256"] == digest(RECEIPTS / "hpg-generated-canary.json")
    assert got["cpu_commissioning_sha256"] == digest(SOURCE / "commissioning-decision.json")
    assert got["native_held_wire_sha256"] == geometry["held_wire_sha256"]
    assert got["no_labels_or_inference_accuracy"] and terminal["no_labels_opened"]
    assert calibration["radius"] == got["fixed_radius"] == 0.375
    assert len(got["measured_position_balance"]) == 9
    assert set(got["measured_position_balance"].values()) == {48}
    assert got["paired_tables"] == geometry["new_held_tables"] == 48
    assert geometry["views"] == 790
    assert got["measured_group_decisions"] == 3 * (geometry["b4"] + geometry["b2"]) == 609
    assert got["measured_full_replays_skipped"] == 195
    fraction = got["measured_full_replays_skipped"] / got["measured_group_decisions"]
    assert fraction == got["full_group_skip_fraction"]
    contrast = got["measured_unpooled_and_pooled_fidelity"]
    assert contrast["shared_vs_full"]["pooled_sign_or_tie_changes"] == 120
    assert contrast["guarded_vs_full"]["pooled_sign_or_tie_changes"] == 0
    assert contrast["guarded_vs_full"]["raw_different"] == 849
    assert contrast["guarded_vs_full"]["paired_claims"] == 1185
    assert contrast["guard_fallback_vs_independent_full"]["raw_values"] == 3240
    assert contrast["guard_inline_probe_vs_shared"]["raw_values"] == 4740
    assert contrast["guard_fallback_vs_independent_full"]["raw_different"] == 0
    assert contrast["guard_inline_probe_vs_shared"]["raw_different"] == 0
    timing = got["time_and_peak"]["guarded_vs_full"]["synced_time"]
    gates = {"minimum_skip": fraction >= 0.25,
             "zero_pooled_decision_or_tie_mismatches": not contrast["guarded_vs_full"]["pooled_sign_or_tie_changes"],
             "minimum_median_gain": timing["paired_median_reduction"] >= 0.10,
             "positive_gain_lower_bound": timing["conditional_reduction_95"][0] > 0}
    assert got["checks"] == gates and got["engineering_gate_passed"] == all(gates.values())
    assert abs(got["mismatch_counts"]["different"]["zero_event_table_upper_if_iid_95"] -
               (1 - 0.05**(1/48))) < 1e-12
    print("Verified E162 sealed provenance, numerical fidelity and missed latency gate.")


if __name__ == "__main__":
    main()
