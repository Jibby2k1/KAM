"""Independent generated admission readback using only the count-level receipts."""
from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json

from rms_source_pin import STABLE_KEYS


HERE = Path(__file__).resolve().parent
E222_PIN = "9f34a56b2bf52be34ad9612737478db9caa2cced0091ac859a59935936ed87d7"
EXPECTED_COUNTS = {**dict.fromkeys(("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw",
                                    "pre_noop_raw", "post_noop_raw"), 10),
                   **dict.fromkeys(("e225_recomputed_raw", "e225_recomputed_scores", "altered_full_norm_raw"), 16)}


def demand(condition, detail):
    if not condition:
        raise ValueError(detail)


def file_pin(path):
    return sha256(path.read_bytes()).hexdigest()


def gate(z):
    raw = z["raw_interaction_coefficient_rms"]
    p = z["projected_realized_displacement"]
    r = z["rotated_realized_displacement"]
    projected = z["projected_interaction_coefficient_rms"]
    drift = z["projected_intercept_first_second_rms_drift"] + z["rotated_intercept_first_second_rms_drift"]
    demand(len(drift) == 6 and all(isfinite(x) and x >= 0 for x in [raw, p, r, projected, *drift]),
           "Invalid generated shape telemetry")
    return (raw > 1e-6 and projected <= .25*raw and max(abs(p-raw), abs(r-raw)) <= .20*raw and
            abs(p-r) <= .10*raw and max(drift) <= .25*raw)


def verify(r, lock, expected_protocol, expected_lock):
    demand(r["generated_only"] is True and r["native_fill"] is None and r["native_wire_available"] is False and
           r["roles_available"] is False and r["saved_hidden_or_logit_tensors"] is False and
           r["study"] == lock["study"] and r["checkpoint"] == lock["model"] and
           r["protocol_sha256"] == expected_protocol and r["lock_sha256"] == expected_lock and
           all(r["rms_source"][k] == lock["rms_source"][k] for k in STABLE_KEYS) and
           isinstance(r["rms_source"]["python"], str) and len(r["rms_source"]["legacy_ast_dump_sha256"]) == 64 and
           r["source_pin_repair_sha256"] == file_pin(HERE / "SOURCE_PIN_REPAIR.md") and
           r["e222_prerequisite"]["external_generated_e222_receipt_sha256"] == E222_PIN and
           0 < r["elapsed_s"] < lock["gpu_call_timeout_seconds"] and
           0 < max(r["peak_device_bytes"].values()) <= lock["allocator_cap_bytes"], "Unexpected generated-only custody")
    widths = {"64": 8, "96": 16, "128": 16, "192": 8}
    demand(set(r["by_width"]) == set(widths), "Wrong generated physical widths")
    outcomes = {}
    for width, count in widths.items():
        w = r["by_width"][width]
        demand(w["full_shape"] == [8, int(width)] and w["target_steps"] == count and w["hidden_width"] == 4096 and
               w["parity_counts"] == EXPECTED_COUNTS and set(w["by_blind_center"]) == {"a", "b"},
               "Wrong width, full parity or edit census")
        outcomes[width] = {}
        for center, fields in w["by_blind_center"].items():
            outcomes[width][center] = {}
            for stage in ("pre", "post"):
                t = fields[stage]
                v = gate(t)
                demand(t["positions"] == count and t["hidden_width"] == 4096 and
                       bool(t["live_numerical_gate_passed"]) == v, "Numerical gate did not reconcile")
                outcomes[width][center][stage] = v
            for key in ("projected", "rotated"):
                values = fields["gain_diagnostics"][key]
                demand(len(values) == 4 and all(0 < x["gain_ratio_min"] <= x["gain_ratio_max"] and
                       0 <= x["raw_frozen_recomputed_changed"] <= count*4096 for x in values) and
                       all(all(isfinite(v) and v >= 0 for v in x.values()) for x in values),
                       "Incomplete or invalid scalar gain diagnostics")
        width_pass = all(v for control in outcomes[width].values() for v in control.values())
        demand(w["all_numeric_gates"] is width_pass, "Width verdict differs from independent gate")
    verdict = all(v for x in outcomes.values() for control in x.values() for v in control.values())
    demand(r["generated_all_raw_and_numeric_gates_passed"] is verdict and
           r["status"] == ("generated-qualified" if verdict else "generated-precision-stop"),
           "Terminal status differs from independent gate")
    return {"generated_only": True, "no_op_and_original_e225_parity": True, "by_width_gate": outcomes,
            "generated_all_raw_and_numeric_gates_passed": verdict}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    lock = HERE / "LOCK_E232.json"
    result = verify(json.loads(args.admission.read_bytes()), json.loads(lock.read_bytes()),
                    file_pin(HERE / "PROTOCOL_E232.md"), file_pin(lock))
    result["admission_sha256"] = file_pin(args.admission)
    with args.summary.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
