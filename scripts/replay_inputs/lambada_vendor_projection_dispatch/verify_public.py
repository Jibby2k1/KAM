"""Independent scope, kernel signature and numeric count checks for E212."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def classify(capture):
    kernels = capture["device_kernel_counts"]
    assert len(kernels) == 2 and set(kernels.values()) == {1}
    multiply, = (k for k in kernels if "cutlass::Kernel2" in k)
    reduce, = (k for k in kernels if "cublasLt::splitKreduce_kernel" in k)
    if "int, float, __nv_bfloat16" in reduce:
        precision = "float"
    else:
        assert "int, __nv_bfloat16, __nv_bfloat16" in reduce
        precision = "bfloat16"
    return multiply, precision


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        assert sha256((ROOT / name).read_bytes()).hexdigest() == want, name
    x = json.loads((ROOT / "receipts/terminal.json").read_bytes())
    assert x["status"] == "generated-trace-complete"
    assert x["events_complete"] and x["stable_repeat_counts"] and not x["native_wire_accepted"]
    assert len(x["by_view"]) == 3
    counts = {}
    for result in x["by_view"].values():
        left, right = result["captures"]
        assert len(left) == len(right) == 18
        assert all(left[k]["device_kernel_counts"] == right[k]["device_kernel_counts"] for k in left)
        for flag in (0, 1):
            for op in ("q_proj", "k_proj", "v_proj"):
                a, p = classify(left[f"e212/{flag}/compact40_scatter/{op}"])
                b, q = classify(left[f"e212/{flag}/wide64_prefix/{op}"])
                assert classify(left[f"e212/{flag}/native64/{op}"]) == (b, q)
                if op == "q_proj":
                    assert a == b and "128x128" in a and p == q == ("bfloat16" if flag else "float")
                else:
                    assert "64x64" in a and "128x64" in b and p == "float"
                    assert q == ("bfloat16" if flag else "float")
        for op, flags in result["numeric_width_only_counts"].items():
            for flag, z in flags.items():
                counts[op, flag] = counts.get((op, flag), 0) + z["changed_raw_bits"]
    assert counts == {("q_proj", "true"): 0, ("q_proj", "false"): 0,
                      ("k_proj", "true"): 106430, ("k_proj", "false"): 136,
                      ("v_proj", "true"): 226855, ("v_proj", "false"): 727}
    print("Verified 108 profile windows, repeat names and exact stock BF16 discrepancy counts.")
