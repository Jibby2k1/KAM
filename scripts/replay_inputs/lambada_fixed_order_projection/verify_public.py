"""Verify the generated fixed-order kernel's receipts from first principles."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def pinned(file, expected):
    data = (ROOT / file).read_bytes()
    assert sha256(data).hexdigest() == expected, file
    return data


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        pinned(name, want)
    terminal = json.loads((ROOT / "receipts/terminal.json").read_bytes())
    assert terminal["status"] == "generated-only-complete"
    assert not terminal["native_wire_accepted"] and not terminal["native_timing"]
    assert terminal["cuda_canary"]["exact_rounded_reference"] and terminal["cuda_canary"]["exact_wider_rows"]
    records = []
    for tag, pin in terminal["work_sha256s"].items():
        block = json.loads(pinned(f"receipts/projection-{tag}.json", pin))
        assert block["fused_duplicate_weight_bytes"] == 48 * 2**20
        records += [case for by_seed in block["by_seed"].values() for case in by_seed.values()]
    assert len(records) == terminal["cases"] == 27
    for case in records:
        assert case["input_rows_exact"]
        assert case["identical_ptx_by_layout"] and len({tuple(x) for x in case["compiled_ptx_by_layout"].values()}) == 1
        for results in case["across_layouts"].values():
            for lane in ("triton_fused", "triton_separate"):
                assert all(v[lane] for v in case["same_arm_layout_repeats"].values())
                assert all(v["changed_raw_bits"] == 0 for v in results[lane].values())
        for results in case["within_layouts"].values():
            assert all(z["fused_vs_fp32"]["max_abs"] <= .0625 and z["separate_vs_fp32"]["max_abs"] <= .0625
                       for z in results.values())
    k = [z["within_layouts"]["k_proj"]["compact40_actual"] for z in records]
    assert sum(z["fused_vs_stock"]["changed_raw_bits"] for z in k) == 4227
    assert sum(z["fused_vs_fp32"]["changed_raw_bits"] for z in k) == 5205
    timings = [z["timing"]["projection_only"] for z in records if z["timing"] is not None]
    assert len(timings) == 3
    assert all(z["compact40_actual/triton_fused"]["median_us"] > z["native64/stock"]["median_us"] for z in timings)
    assert terminal["decisions"] == {"fused_cross_layout_exact": True, "isolated_fused_opportunity": False,
                                      "rounded_fp32_compatibility": True, "separate_cross_layout_exact": True}
    print("Verified shape-stable separate and fused projection in 27 cases and the isolated timing stop.")
