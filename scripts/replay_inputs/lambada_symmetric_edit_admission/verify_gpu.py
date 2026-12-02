"""Independently verify the E222 GPU admission from aggregate generated records."""
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GPU_PIN = "9f34a56b2bf52be34ad9612737478db9caa2cced0091ac859a59935936ed87d7"
TAGS = {"0-untouched-pretrained", "731201-lower_lr_kl05-kam", "731201-lower_lr_kl05-dot"}
SITES = {"layer_07.ingress", "final_norm_input"}


def body(path, pin):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == pin
    return json.loads(raw)


def main():
    result = body(ROOT / "receipts/generated-receipt.json", GPU_PIN)
    source = ROOT / "source"
    lock = body(source / "LOCK.json", result["lock_sha256"])
    assert sha256((source / "PROTOCOL.md").read_bytes()).hexdigest() == result["protocol_sha256"]
    assert result["study"] == lock["study"] and result["generated_only"] is True
    assert result["native_fill"] is None and result["native_wire_available"] is False
    assert result["role_map_available"] is False and result["e214_loaded_same_model_registry"] is True
    assert set(result["generated_reports"]) == TAGS
    assert result["runtime"]["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert 0 < result["peak_device_bytes"] <= 80 * 1024**3 and 0 < result["elapsed_seconds"] < 1200
    by_site = {site: [] for site in SITES}
    for report in result["generated_reports"].values():
        assert set(report["widths"]) == {"64", "96", "128", "192"}
        assert set(report["teacher_forcing"]) == SITES
        for control in report["teacher_forcing"].values():
            assert control["earlier_prediction_bits_equal"] is True and control["later_base_changes"] > 0
            assert all(item["base_gate"] and item["future_mutant_gate"]
                       for item in control["numeric_gate_cross_reference"])
        for width in report["widths"].values():
            assert set(width) == SITES
            for site, traced in width.items():
                assert traced["no_hook_gather_and_scatter_noop_bits_equal_all_ten"] is True
                assert traced["exact_non_target_bits_all_edits"] and traced["all_live_numeric_gates_passed"]
                assert set(traced["by_blind_center"]) == {"a", "b"}
                for z in traced["by_blind_center"].values():
                    size = z["intended_edit_rms"]
                    retained = z["projected_residual_relative_to_raw"]
                    mismatch = z["relative_projection_and_sham_displacement_mismatch"]
                    drift = z["largest_relative_displacement_drift_from_intended"]
                    assert all(map(isfinite, (size, retained, mismatch, drift)))
                    assert size == z["raw_interaction_coefficient_rms"] > lock["limits"]["minimum_live_interaction_rms"]
                    assert retained == z["projected_interaction_coefficient_rms"] / size
                    assert mismatch == abs(z["projected_realized_displacement"] - z["rotated_realized_displacement"]) / size
                    assert retained <= lock["limits"]["max_projected_fraction"]
                    assert mismatch <= lock["limits"]["max_displacement_mismatch_ratio"]
                    assert drift <= lock["limits"]["max_displacement_drift_ratio"]
                    assert z["pointwise_rounding_bound_max_abs_excess"] <= z["planned_effect_tolerance"]
                    assert z["live_numerical_gate_passed"] is True
                    by_site[site].append((retained, mismatch))
    assert all(len(cases) == 24 for cases in by_site.values())
    assert result["generated_numeric_and_raw_parity_passed"] is True
    verification = {site: {"generated_cells": len(cases), "max_retained": max(x[0] for x in cases),
                           "max_displacement_mismatch": max(x[1] for x in cases)}
                    for site, cases in by_site.items()}
    print(json.dumps({"gpu_receipt_sha256": GPU_PIN, "by_site": verification}, sort_keys=True))


if __name__ == "__main__":
    main()
