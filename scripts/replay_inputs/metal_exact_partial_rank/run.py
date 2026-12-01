#!/usr/bin/env python3
"""Compare exact CPU and Metal top-128 ranking on ready generated score rows."""

from argparse import ArgumentParser
import ctypes
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from guard import guarded
from reference import partial_stable_descending, reference


BASE = Path(__file__).resolve().parent
K = 128
TILE = 1024
THREADS = 256
CPU_ARMS = ("cpu_published", "cpu_native")
GPU_ARMS = ("metal_tree_device_ready", "metal_heap_device_ready", "metal_tree_host_ready", "metal_heap_host_ready")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ascii_fixture():
    names = [b"z", b"aa", b"A", b"AA", b"2", b"_", b"aa", b"A", b"a", b"A-"]
    ids = [11, 90, 73, 61, 9, 82, 20, 14, 3, 42]
    scores = [1., 0., 1., 1., 1., 1., -0., 1., 1., 1.]
    raw_position = np.lexsort((ids, names))
    canonical_scores = np.asarray(scores, dtype=np.float32)[raw_position]
    expected = [ids[i] for i in sorted(range(len(names)), key=lambda i: (-scores[i], names[i], ids[i]))]
    result = np.asarray(ids)[raw_position][reference(canonical_scores, len(ids))]
    require(np.array_equal(result, expected), "ASCII-or-row tie ordering fixture failed")


def bank(width, seed):
    rng = np.random.default_rng(seed + width)
    names = np.asarray([
        f"{head}{letter}{number:03d}".encode("ascii")
        for head in ("a", "A", "z", "Z", "2", "_", "-")
        for letter in ("a", "A") for number in range(17)
    ])
    ids = rng.permutation(width).astype(np.int32)
    strings = names[rng.integers(0, len(names), width)]
    return ids[np.lexsort((ids, strings))]


def workload(seed, width, queries, regime):
    rng = np.random.default_rng(seed * 11 + width * 7 + queries)
    if regime == "continuous":
        return rng.standard_normal((queries, width), dtype=np.float32)
    if regime == "all_equal":
        scores = np.zeros((queries, width), dtype=np.float32)
        scores[:, ::2] = np.float32(-0.0)
        return scores
    if regime == "cutoff_tie_with_float32_neighbors":
        scores = (-5. + rng.random((queries, width), dtype=np.float32) * 4.).astype(np.float32)
        one = np.float32(1.)
        high = np.nextafter(one, np.float32(2.))
        low = np.nextafter(one, np.float32(0.))
        for row in scores:
            positions = rng.choice(width, size=min(width, K * 4), replace=False)
            row[positions[:40]] = high
            row[positions[40:67]] = np.nextafter(high, np.float32(2.))
            row[positions[67:K * 3]] = one
            row[positions[K * 3:]] = low
        return scores
    require(regime == "signed_zero_and_subnormal_ties", "invalid generated regime")
    smallest = np.nextafter(np.float32(0.), np.float32(1.))
    levels = np.array([-4 * smallest, -smallest, -0.0, 0.0], dtype=np.float32)
    scores = levels[rng.integers(0, len(levels), size=(queries, width))]
    for row in scores:
        positions = rng.choice(width, size=min(width, 33), replace=False)
        row[positions[:17]] = np.float32(smallest)
        row[positions[17:]] = np.float32(2 * smallest)
    return scores


def python_keys(scores):
    raw = scores.view(np.uint32)
    bits = np.where((raw & np.uint32(0x7fffffff)) == 0, np.uint32(0), raw)
    return bits ^ np.where(bits >> np.uint32(31), np.uint32(0xffffffff), np.uint32(0x80000000))


class Native:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        self.native = self.lib.native_top128
        self.native.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        self.native.restype = None
        self.ordered_heap = self.lib.merge_top128
        self.ordered_heap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        self.ordered_heap.restype = ctypes.c_int

    def select(self, scores, scratch, output):
        queries, width = scores.shape
        self.native(scores.ctypes.data, width, queries, scratch.ctypes.data, output.ctypes.data)
        return output

    def merge(self, tile_winners, tiles, queries, output):
        check = self.ordered_heap(tile_winners.ctypes.data, tiles, queries, output.ctypes.data)
        require(check == 1, "ordered tile merge lacked enough valid rows")
        return output


class CPUPlan:
    def __init__(self, native, width, queries, ids):
        self.native = native
        self.width = width
        self.queries = queries
        self.ids = ids
        self.scratch = np.empty(width, dtype=np.uint32)
        self.output = np.empty((queries, K), dtype=np.uint32)

    def published(self, scores):
        return self.ids[np.stack([
            guarded(row, K, partial_stable_descending, reference) for row in scores
        ])]

    def direct(self, scores):
        return self.ids[self.native.select(scores, self.scratch, self.output)]

    def from_tiles(self, rows, tiles):
        return self.ids[self.native.merge(rows, tiles, self.queries, self.output)]


class GPUPlan:
    def __init__(self, torch, library, cpu):
        self.torch = torch
        self.lib = library
        self.cpu = cpu
        count = (cpu.width + TILE - 1) // TILE
        self.tiles = count
        self.tile_cfg = torch.tensor([cpu.width, count], dtype=torch.int32, device="mps")
        self.tile_winners = self.storage(count)
        self.steps = []
        while count > 1:
            next_count = (count + 1) // 2
            conf = torch.tensor([count, next_count], dtype=torch.int32, device="mps")
            self.steps.append((self.storage(next_count), conf, next_count))
            count = next_count

    def storage(self, count):
        return self.torch.empty((self.cpu.queries * count * K, 2), dtype=self.torch.int32, device="mps")

    def upload(self, scores):
        return self.torch.from_numpy(scores).to("mps")

    def complete(self, scores, tree):
        self.lib.select_tiles(scores, self.tile_winners, self.tile_cfg,
                              threads=(self.cpu.queries * self.tiles * THREADS,), group_size=(THREADS,))
        output = self.tile_winners
        if tree:
            for buffer, config, n in self.steps:
                self.lib.merge_tiles(output, buffer, config,
                                     threads=(self.cpu.queries * n * THREADS,), group_size=(THREADS,))
                output = buffer
        self.torch.mps.synchronize()
        host = output.cpu().numpy().view(np.uint32)
        if tree:
            return self.cpu.ids[host[:, 1].reshape(self.cpu.queries, K)]
        return self.cpu.from_tiles(host, self.tiles)


def full_order(scores, ids):
    return ids[np.stack([reference(row, K) for row in scores])]


def cpu_fixture_tiles(scores):
    queries, width = scores.shape
    tiles = (width + TILE - 1) // TILE
    output = np.zeros((queries, tiles, K, 2), dtype=np.uint32)
    output[:, :, :, 1] = np.iinfo(np.uint32).max
    for qi, row in enumerate(scores):
        for j, start in enumerate(range(0, width, TILE)):
            piece = row[start:start + TILE]
            idx = reference(piece, min(len(piece), K))
            output[qi, j, :len(idx), 0] = python_keys(piece)[idx]
            output[qi, j, :len(idx), 1] = start + idx
    return output, tiles


def fixture(native, plan, torch=None, library=None):
    ascii_fixture()
    data = plan["data"]
    counters = {arm: 0 for arm in CPU_ARMS + ("independent_cpu_tile_merge_fixture",)}
    if torch is not None:
        counters.update({arm: 0 for arm in GPU_ARMS})
    for width in data["fixtures"]:
        ids = bank(width, data["fixture_seed"])
        cpu = CPUPlan(native, width, 3, ids)
        gpu = GPUPlan(torch, library, cpu) if torch is not None else None
        for i, regime in enumerate(data["regimes"]):
            scores = workload(data["fixture_seed"] + i, width, 3, regime)
            expected = full_order(scores, ids)
            tiles, count = cpu_fixture_tiles(scores)
            routes = {"cpu_published": cpu.published(scores), "cpu_native": cpu.direct(scores),
                      "independent_cpu_tile_merge_fixture": cpu.from_tiles(tiles, count)}
            if gpu is not None:
                resident = gpu.upload(scores)
                routes.update({
                    "metal_tree_device_ready": gpu.complete(resident, True),
                    "metal_heap_device_ready": gpu.complete(resident, False),
                    "metal_tree_host_ready": gpu.complete(gpu.upload(scores), True),
                    "metal_heap_host_ready": gpu.complete(gpu.upload(scores), False),
                })
            for name, observed in routes.items():
                require(np.array_equal(observed, expected), f"exact fixture mismatch in {name} for {width}, {regime}")
                counters[name] += len(scores)
    return counters


def measure(native, torch, library, plan, width, queries):
    data, timing = plan["data"], plan["timing"]
    ids = bank(width, data["fixture_seed"])
    cpu = CPUPlan(native, width, queries, ids)
    gpu = GPUPlan(torch, library, cpu) if torch is not None else None
    panel = [
        workload(seed, width, queries, regime) for seed, regime in zip(data["seeds"], data["regimes"], strict=True)
    ]
    arm_names = CPU_ARMS + GPU_ARMS if gpu is not None else CPU_ARMS
    device = [gpu.upload(rows) for rows in panel] if gpu is not None else [None] * len(panel)

    def run(arm, row, residence):
        if arm == "cpu_published":
            return cpu.published(row)
        if arm == "cpu_native":
            return cpu.direct(row)
        return gpu.complete(gpu.upload(row) if arm.endswith("host_ready") else residence,
                            arm.startswith("metal_tree"))

    for rows, residence in zip(panel, device, strict=True):
        expected = full_order(rows, ids)
        for arm in arm_names:
            require(np.array_equal(run(arm, rows, residence), expected),
                    f"exact timing-row mismatch in {arm}, {width}, {queries}")
    clocks = {arm: [] for arm in arm_names}
    orders = []
    rng = np.random.default_rng(timing["seed"] + width + queries)
    repeat = timing["panel_repeats"]
    for _ in range(timing["blocks"]):
        arm_order = rng.permutation(arm_names).tolist()
        orders.append(arm_order)
        for arm in arm_order:
            start = perf_counter_ns()
            for _ in range(repeat):
                for rows, residence in zip(panel, device, strict=True):
                    run(arm, rows, residence)
            clocks[arm].append((perf_counter_ns() - start) / (repeat * len(panel) * 1e6))
    gpu_checks = {}
    for arm in GPU_ARMS if gpu is not None else ():
        comparison = {}
        for control in CPU_ARMS:
            ratios = [a / b for a, b in zip(clocks[arm], clocks[control], strict=True)]
            comparison[control] = {"paired_ratios": ratios, "paired_median_ratio": median(ratios),
                                   "blocks_meeting_15pct": sum(x <= .85 for x in ratios)}
        gpu_checks[arm] = {"comparisons": comparison,
                           "crossover": all(x["paired_median_ratio"] <= .85 and x["blocks_meeting_15pct"] >= 6
                                            for x in comparison.values())}
    cpu_comparison = median([a / b for a, b in zip(clocks["cpu_native"], clocks["cpu_published"], strict=True)])
    result = {
        "candidates": width, "queries_per_batch": queries,
        "exact_generated_rows_per_arm": sum(len(rows) for rows in panel),
        "elapsed_blocks_ms": clocks,
        "arms_median_ms": {arm: median(clocks[arm]) for arm in arm_names},
        "timing_order": orders, "gpu_gate": gpu_checks,
        "paired_median_native_cpu_ratio_vs_published": cpu_comparison,
    }
    if gpu is not None:
        result["transfer_bytes_per_call"] = {
            "standalone_score_input": queries * width * 4,
            "tile_host_merge_return": queries * gpu.tiles * K * 8,
            "device_merge_return": queries * K * 8,
            "final_host_canonical_ids": queries * K * 4,
        }
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu-only", action="store_true")
    cli.add_argument("--fixture-only", action="store_true")
    args = cli.parse_args()
    lock = json.loads((BASE / "lock.json").read_bytes())
    for name, sha in lock["source_sha256"].items():
        require(digest(BASE / name) == sha, "frozen code changed")
    require(digest(args.native) == lock["native_binary_sha256"], "native library differs")
    plan = json.loads((BASE / "protocol.json").read_bytes())
    require(digest(BASE / "reference.py") == plan["source"]["published_partial_sha256"]
            and digest(BASE / "guard.py") == plan["source"]["published_guard_sha256"], "published control changed")
    torch = None
    library = None
    if not args.cpu_only:
        import torch
        require(torch.__version__ == plan["source"]["pytorch"]
                and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
                and torch.mps.is_available(), "locked local Metal environment unavailable")
        torch.set_num_threads(1)
        library = torch.mps.compile_shader((BASE / "select.metal").read_text())
    native = Native(args.native)
    fixtures = fixture(native, plan, torch, library)
    if args.fixture_only:
        print(json.dumps({"exact_fixture_rows_each_arm": fixtures}, sort_keys=True))
        return
    rows = [measure(native, torch, library, plan, width, queries) for width, queries in product(
        plan["data"]["candidate_widths"], plan["data"]["queries_per_batch"],
    )]
    supported = [row for row in rows if row["candidates"] in plan["data"]["primary_supported_widths"]]
    report = {
        "lock_sha256": digest(BASE / "lock.json"),
        "runtime": {"platform": platform.platform(), "numpy": np.__version__,
                    "torch": torch.__version__ if torch is not None else None},
        "exact_fixture_rows_each_arm": fixtures, "comparison": rows,
        "all_supported_shape_gpu_gates": {
            arm: all(row["gpu_gate"][arm]["crossover"] for row in supported)
            for arm in GPU_ARMS if torch is not None
        },
        "native_cpu_gate": all(row["paired_median_native_cpu_ratio_vs_published"] <= .90
                               for row in supported if row["queries_per_batch"] == 1),
    }
    with args.output.open("x") as f:
        f.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"gpu": report["all_supported_shape_gpu_gates"], "cpu": report["native_cpu_gate"]}))


if __name__ == "__main__":
    main()
