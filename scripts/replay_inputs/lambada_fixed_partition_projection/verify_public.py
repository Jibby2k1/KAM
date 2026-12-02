"""Read the generated-only E210 receipts and recompute its core decisions."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def pinned(path, expected):
    raw = (ROOT / path).read_bytes()
    assert sha256(raw).hexdigest() == expected, path
    return json.loads(raw)


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ", 1)
        assert sha256((ROOT / name).read_bytes()).hexdigest() == pin, name
    term = json.loads((ROOT / "receipts/terminal.json").read_bytes())
    assert term["status"] == "generated-only-complete"
    assert not term["native_timing"] and not term["native_wire_accepted"]
    canary = pinned("receipts/canary.json", term["cuda_canary_sha256"])
    assert canary["passed"] and canary["left_order_discriminator"]
    assert sum(x["attested_tiny_signed_zero_exception_used"] for x in canary["cases"]) == 1
    rows = []
    for name, pin in term["work_sha256s"].items():
        x = pinned(f"receipts/projection-{name}.json", pin)
        assert x["fused_duplicate_bf16_weight_bytes"] == 48 * 2**20
        rows += [c for batch in x["by_seed"].values() for c in batch.values()]
    assert len(rows) == term["cases"] == 27
    for c in rows:
        for lane in ("split", "e207_fused"):
            assert c["same_ptx_over_layouts"][lane]
            assert all(z[lane] for z in c["same_arm_repeats"].values())
            assert all(x["changed_raw_bits"] == 0 for op in c["across_layouts"][lane].values()
                       for x in op.values())
            assert all(op[f"{lane}_vs_fp32"]["max_abs"] <= .0625 for by in c["within_layouts"].values()
                       for op in by.values())
    timing = [c["timing"] for c in rows if c["timing"] is not None]
    assert len(timing) == 3
    for item in timing:
        m = item["logical_memory"]
        assert m["compact40_actual"]["split_scratch_bytes"] == 15 * 2**20
        assert m["native64"]["split_scratch_bytes"] == 24 * 2**20
        t = item["projection_only"]
        assert t["compact40_actual/split"]["median_us"] > t["native64/stock"]["median_us"]
        assert t["compact40_actual/split"]["median_us"] > t["compact40_actual/e207_fused"]["median_us"]
        assert t["native64/split"]["median_us"] < t["native64/e207_fused"]["median_us"]
    assert not term["decisions"]["isolated_split_opportunity"]
    print("Verified 27 split and fused parity cases, the timing stop and one exact zero-sign exception.")
