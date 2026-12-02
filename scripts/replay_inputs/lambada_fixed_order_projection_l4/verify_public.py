"""Verify E211 numerical controls, L4 resource guard and isolated timing stop."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ", 1)
        assert digest(name) == pin, name
    t = read("receipts/terminal.json")
    assert t["runtime"]["gpu"] == "NVIDIA L4" and t["runtime"]["triton"] == "3.4.0"
    assert not t["native_wire_accepted"] and not t["native_timing"]
    assert t["status"] == "generated-only-complete"
    g = read("receipts/l4-device-guard.json")
    assert g == {"peak_bytes": 16401825792, "ceiling_bytes": 21 * 2**30, "passed": True}
    rows = []
    for tag, pin in t["work_sha256s"].items():
        file = f"receipts/projection-{tag}.json"
        assert digest(file) == pin
        data = read(file)
        assert max(data["peak"].values()) <= g["peak_bytes"]
        rows += [row for seed in data["by_seed"].values() for row in seed.values()]
    assert len(rows) == 27 == t["cases"]
    assert all(z["input_rows_exact"] and z["identical_ptx_by_layout"] for z in rows)
    for z in rows:
        for f in z["across_layouts"].values():
            for lane in ("triton_fused", "triton_separate"):
                assert all(q["changed_raw_bits"] == 0 for q in f[lane].values())
                assert all(q[lane] for q in z["same_arm_layout_repeats"].values())
        for p in z["within_layouts"].values():
            for f in p.values():
                assert f["separate_vs_fused"]["changed_raw_bits"] == 0
                assert f["fused_vs_fp32"]["max_abs"] <= .0625
    k = [z["within_layouts"]["k_proj"]["compact40_actual"] for z in rows]
    assert sum(z["fused_vs_stock"]["changed_raw_bits"] for z in k) == 599979
    assert sum(z["fused_vs_fp32"]["changed_raw_bits"] for z in k) == 7038
    timing = [z["timing"]["projection_only"] for z in rows if z["timing"] is not None]
    assert len(timing) == 3
    assert all(z["compact40_actual/triton_fused"]["median_us"] > z["native64/stock"]["median_us"] for z in timing)
    assert t["decisions"] == {"fused_cross_layout_exact": True, "isolated_fused_opportunity": False,
                               "rounded_fp32_compatibility": True, "separate_cross_layout_exact": True}
    print("Verified all L4 layout cases, hardware guard and isolated timing stop.")
