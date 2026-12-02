"""Exact CPU fixture for partition coverage, scratch layout and FP32 addition order."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_split_projection import decide


def ceil_div(a, b):
    return (a + b - 1) // b


def split_integer(x, w):
    rows, features = x.shape
    cols = w.shape[0]
    part_width = ceil_div(features, 4)
    partial = np.zeros(4 * rows * cols, dtype=np.int64)
    store_hits = np.zeros_like(partial)
    visit = []
    for p in range(4):
        active = []
        accum = np.zeros((rows, cols), dtype=np.int64)
        for tile in range(ceil_div(part_width, 32)):
            start = tile * 32
            inner = range(start, min(start + 32, part_width))
            selected = [p * part_width + i for i in inner if p * part_width + i < features]
            accum += x[:, selected] @ w[:, selected].T
            active.extend(selected)
        visit.extend(active)
        for m in range(rows):
            start = (p * rows + m) * cols
            partial[start:start + cols] = accum[m]
            store_hits[start:start + cols] += 1
    assert visit == list(range(features)) and (store_hits == 1).all()
    planes = partial.reshape(4, rows, cols)
    return ((planes[0] + planes[1]) + planes[2]) + planes[3]


def left_float32(values):
    p0, p1, p2, p3 = map(np.float32, values)
    return np.float32(np.float32(np.float32(p0 + p1) + p2) + p3)


def rounded_bf16_bits(x):
    # FP32-to-BF16 round-to-nearest-even for the finite fixture.
    raw = np.float32(x).view(np.uint32).item()
    return (raw + 0x7FFF + ((raw >> 16) & 1)) >> 16


def test_decision():
    pair = {"nv_vs_compact": {"changed_raw_bits": 0}}
    exact = {lane: {"q": pair, "k": pair, "v": pair} for lane in ("split", "e207_fused")}
    cmp = {
        "native": {op: {"split_vs_fp32": {"max_abs": .0625}, "e207_fused_vs_fp32": {"max_abs": .0625}}
                   for op in ("q", "k", "v")},
    }
    timing = {"projection_only": {"compact40_actual/split": {"median_us": 9}, "native64/stock": {"median_us": 10}}}
    row = {"same_ptx_over_layouts": {"split": True, "e207_fused": True},
           "same_arm_repeats": {"native": {"split": True, "e207_fused": True}},
           "across_layouts": exact, "within_layouts": cmp, "timing": None}
    fast = {**row, "timing": timing}
    data = [row] * 24 + [fast] * 3
    assert decide(data)["isolated_split_opportunity"]
    slow = {**timing["projection_only"], "compact40_actual/split": {"median_us": 10}}
    data[-1] = {**fast, "timing": {"projection_only": slow}}
    assert not decide(data)["isolated_split_opportunity"]
    data[-1] = {**fast, "same_ptx_over_layouts": {"split": False, "e207_fused": True}}
    assert not decide(data)["isolated_split_opportunity"]
    data[-1] = {**fast, "within_layouts": {"native": {"q": {
        "split_vs_fp32": {"max_abs": .063}, "e207_fused_vs_fp32": {"max_abs": 0}}}}}
    assert not decide(data)["isolated_split_opportunity"]
    return 4


def run():
    count = 0
    for m in (1, 16, 17, 33):
        for n in (7, 63, 64, 65):
            for k in (1, 3, 32, 33, 65, 127, 128, 129, 4096):
                x = (np.arange(m * k).reshape(m, k) % 9) - 4
                w = (np.arange(n * k).reshape(n, k) % 7) - 3
                expected = x @ w.T
                wide = np.pad(x, ((13, 4), (0, 0)))
                assert np.array_equal(expected, split_integer(x, w))
                assert np.array_equal(expected, split_integer(wide, w)[13:13+m])
                count += 2
    operands = list(map(np.float32, (2**25, 1, -2**25, 1)))
    left = left_float32(operands)
    balanced = np.float32((operands[0] + operands[1]) + (operands[2] + operands[3]))
    assert rounded_bf16_bits(left) == 0x3F80 and rounded_bf16_bits(balanced) == 0x0000
    return {"passed": True, "exact_shape_and_placement_cases": count, "decision_checks": test_decision(),
            "left_fp32_rounds_to_one_pairwise_rounds_to_zero": True,
            "cuda_compilation_validated": False, "device": "CPU", "numpy_version": np.__version__}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    text = json.dumps(run(), sort_keys=True, separators=(",", ":")) + "\n"
    with args.out.open("x") as out:
        out.write(text)
    print(sha256(text.encode()).hexdigest())
