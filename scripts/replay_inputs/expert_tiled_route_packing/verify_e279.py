"""Replay the E279 generated operator decision from paired raw clocks."""

import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median


RECORD = Path(__file__).resolve().parent
STUDY = "kam-e279-ordered-route-packing-v1"
SHAPES = ((32, 48, 12288), (32, 48, 20480), (16, 32, 512), (32, 48, 12292))
SEEDS = (279047, 279071)
TRAFFIC = ("balanced_counts", "zipf")
ARMS = ("stock", "sort64", "sort32", "tiles")
CLOCKS = ("wall_ms_per_update", "cuda_event_ms_per_update")


def checked_json(name, digest):
    raw = (RECORD / name).read_bytes()
    assert sha256(raw).hexdigest() == digest, name
    return json.loads(raw)


def close(measured, expected):
    assert math.isclose(measured, expected, rel_tol=1e-12, abs_tol=1e-12), (measured, expected)


def p95(values):
    ordered = sorted(values)
    assert len(ordered) == 5 and all(math.isfinite(v) and v > 0 for v in ordered)
    return 0.2 * ordered[3] + 0.8 * ordered[4]


def verified_clocks(row, clock):
    assert set(row["blocks"]) == set(ARMS)
    assert all(set(block) == set(CLOCKS) for blocks in row["blocks"].values() for block in blocks)
    raw = {arm: [block[clock] for block in row["blocks"][arm]] for arm in ARMS}
    sealed = row["timing"][clock]
    for arm, values in raw.items():
        close(sealed["p50"][arm], median(values))
        close(sealed["p95"][arm], p95(values))
    result = {}
    for arm, ref in product(ARMS[2:], ARMS[:2]):
        savings = median(1 - a / b for a, b in zip(raw[arm], raw[ref], strict=True))
        tail_ratio = p95(raw[arm]) / p95(raw[ref])
        close(sealed["comparisons"][arm][ref]["paired_median_wall_saving"], savings)
        close(sealed["comparisons"][arm][ref]["p95_block_mean_ratio"], tail_ratio)
        result[arm, ref] = (savings, tail_ratio)
    return result


def main():
    result = checked_json("aggregate-53780412.json", "32119f11dbbd5232e3675c479c5a1b98aa08d072068c32196aa7032d10e025a7")
    x86 = checked_json("x86-fixture-53780412.json", "4fa9b519c6e492b5e15587e9ba6bf26e758af6e9c37639bca375a2cb808dd60a")
    arm64 = checked_json("arm64-fixture.json", "055ffba901ef69d2bce6ba53611a9431e4bb5b1b02fcf364733d020f6f53ecf1")
    assert x86.keys() == arm64.keys()
    assert all(x86[k] == arm64[k] for k in x86 if k != "input_pins")
    assert sum(a == b for a, b in zip(x86["input_pins"], arm64["input_pins"], strict=True)) == 0
    assert x86["study"] == result["study"] == STUDY
    assert x86["passed"] and x86["generated_only"] and x86["dedicated_empty_and_partial_control"]
    assert x86["cells"] == 16 and x86["empty_generated_tiles"] == 136
    assert result["generated_only"] and result["empty_partial_gpu_tile_exact"]
    assert result["shape_census"] == x86["shape_census"]
    assert result["status"] == "complete-exact-operator-only"
    assert 0 < result["peak_cuda_bytes"] <= 6 << 30
    assert 0 < result["seconds"] < 360
    scopes = {shape: [] for shape in SHAPES}
    for index, (row, pin, expected) in enumerate(zip(result["rows"], x86["input_pins"], product(SHAPES, SEEDS, TRAFFIC), strict=True)):
        shape, seed, traffic = expected
        assert (tuple(row["shape"]), row["seed"], row["traffic"]) == expected
        assert row["input_pin"] == pin and len(pin) == 64
        assert row["exact_all_arms"] and row["device_tape_orders_exact"]
        assert 0 < row["maximum_collisions"] <= shape[2]
        assert len(row["new_ptx_sha256"]) == 2 and all(len(bytes.fromhex(d)) == 32 for d in row["new_ptx_sha256"])
        for block, order in enumerate(row["arm_orders"]):
            offset = (index + block) % len(ARMS)
            assert tuple(order) == ARMS[offset:] + ARMS[:offset]
        assert len(row["arm_orders"]) == 5
        scopes[shape].append(verified_clocks(row, CLOCKS[0]))
        verified_clocks(row, CLOCKS[1])

    summary = {}
    for shape, rows in scopes.items():
        name = "/".join(map(str, shape))
        summary[name] = {}
        assert len(rows) == 4
        for arm in ARMS[2:]:
            refs = {}
            for ref in ARMS[:2]:
                savings, tails = zip(*(row[arm, ref] for row in rows), strict=True)
                refs[ref] = {"minimum_paired_median_saving": min(savings),
                             "maximum_paired_median_saving": max(savings),
                             "maximum_p95_block_mean_ratio": max(tails)}
            passed = all(r["minimum_paired_median_saving"] >= 0.10
                         and r["maximum_p95_block_mean_ratio"] <= 1.05 for r in refs.values())
            assert passed == result["qualifying_methods_by_shape"][name][arm]
            summary[name][arm] = {"qualified": passed, "reference_ranges": refs}
    print(json.dumps({"cells": 16, "same_runtime_input_pins": 16, "timing_blocks_per_arm": 80,
                      "comparisons": summary, "peak_cuda_bytes": result["peak_cuda_bytes"]},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
