#!/usr/bin/env python3
"""Re-test exact batched top-k with persisted native CPU worker controls."""

from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

BASE = Path(__file__).resolve().parent
ANCESTOR = BASE.parent / "metal_exact_partial_rank"
sys.path.insert(0, str(ANCESTOR))
from run import CPUPlan, GPUPlan, K, Native, bank, full_order, require, workload  # noqa: E402


CPU = ("published_single_cpu", "native_single_cpu", "native_2_workers", "native_4_workers")
GPU = ("metal_tree_device_ready", "metal_tree_host_ready")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Workers:
    def __init__(self, library, size, queries, count, ids):
        self.library = library
        self.ids = ids
        self.result = np.empty((queries, K), dtype=np.uint32)
        self.pool = self.library.make_rank_pool(size, queries, count)
        require(self.pool, "native worker pool unavailable")

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.library.free_rank_pool(self.pool)

    def query(self, scores):
        self.library.rank_with_pool(self.pool, scores.ctypes.data, self.result.ctypes.data)
        return self.ids[self.result]


def pool_library(path):
    library = ctypes.CDLL(str(path))
    library.make_rank_pool.argtypes = [ctypes.c_size_t] * 3
    library.make_rank_pool.restype = ctypes.c_void_p
    library.rank_with_pool.argtypes = [ctypes.c_void_p] * 3
    library.rank_with_pool.restype = None
    library.free_rank_pool.argtypes = [ctypes.c_void_p]
    library.free_rank_pool.restype = None
    return library


def measure(plan, native, pool, width, torch, metal, fixture_only):
    cfg = plan["replay_data"]
    queries = cfg["queries_per_batch"]
    ids = bank(width, cfg["registry_seed"])
    cpu = CPUPlan(native, width, queries, ids)
    gpu = GPUPlan(torch, metal, cpu) if torch is not None else None
    regimes = json.loads((ANCESTOR / "protocol.json").read_bytes())["data"]["regimes"]
    panel = [workload(seed, width, queries, regime) for seed, regime in zip(cfg["seeds"], regimes, strict=True)]
    resident = [gpu.upload(scores) if gpu else None for scores in panel]
    arms = CPU + GPU if gpu else CPU
    with ExitStack() as closer:
        two = closer.enter_context(Workers(pool, width, queries, 2, ids))
        four = closer.enter_context(Workers(pool, width, queries, 4, ids))

        def evaluate(arm, score, prepared):
            if arm == CPU[0]:
                return cpu.published(score)
            if arm == CPU[1]:
                return cpu.direct(score)
            if arm == CPU[2]:
                return two.query(score)
            if arm == CPU[3]:
                return four.query(score)
            return gpu.complete(prepared if arm == GPU[0] else gpu.upload(score), True)

        checked = 0
        for score, device in zip(panel, resident, strict=True):
            reference = full_order(score, ids)
            for arm in arms:
                require(np.array_equal(reference, evaluate(arm, score, device)),
                        f"stable exact reference mismatch in {arm}")
            for _ in range(4):
                require(np.array_equal(four.query(score), reference) and np.array_equal(two.query(score), reference),
                        "persistent worker scheduler repeated exactness mismatch")
            checked += len(score)
        if fixture_only:
            return {"candidates": width, "exact_rows_per_arm": checked}
        rng = np.random.default_rng(cfg["order_seed"] + width)
        times = {arm: [] for arm in arms}
        orders = []
        for _ in range(cfg["blocks"]):
            arm_order = rng.permutation(arms).tolist()
            orders.append(arm_order)
            for arm in arm_order:
                start = perf_counter_ns()
                for _ in range(cfg["panel_repeats"]):
                    for score, device in zip(panel, resident, strict=True):
                        evaluate(arm, score, device)
                times[arm].append((perf_counter_ns() - start) / (1e6 * cfg["panel_repeats"] * len(panel)))
    effects = {}
    for arm in GPU if gpu else ():
        comparisons = {}
        for control in CPU:
            ratios = [a / b for a, b in zip(times[arm], times[control], strict=True)]
            comparisons[control] = {"median_paired_ratio": median(ratios),
                                    "qualifying_blocks": sum(ratio <= .85 for ratio in ratios)}
        effects[arm] = {
            "comparisons": comparisons,
            "passes": all(c["median_paired_ratio"] <= .85 and c["qualifying_blocks"] >= 6
                          for c in comparisons.values()),
        }
    parallel_ratio = median([a / b for a, b in zip(times[CPU[3]], times[CPU[1]], strict=True)])
    return {
        "candidates": width, "exact_rows_per_arm": checked,
        "batch_medians_ms": {name: median(values) for name, values in times.items()},
        "paired_blocks_ms": times, "block_order": orders,
        "four_worker_vs_native_serial_median_ratio": parallel_ratio, "gpu_crossovers": effects,
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pool", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu-only", action="store_true")
    cli.add_argument("--fixture-only", action="store_true")
    args = cli.parse_args()
    lock = json.loads((BASE / "lock.json").read_bytes())
    for name, sha in lock["source_sha256"].items():
        require(digest(BASE / name) == sha, "parallel benchmark lock changed")
    require(digest(args.pool) == lock["pool_binary_sha256"], "native worker library changed")
    plan = json.loads((BASE / "protocol.json").read_bytes())
    prior = json.loads((ANCESTOR / "lock.json").read_bytes())
    require(digest(ANCESTOR / "lock.json") == plan["ancestor"]["lock_sha256"]
            and digest(ANCESTOR / "metal-clean.json") == plan["ancestor"]["registered_clean_result_sha256"],
            "predecessor commitments changed")
    for name, sha in prior["source_sha256"].items():
        require(digest(ANCESTOR / name) == sha, "inherited comparison source changed")
    require(digest(ANCESTOR / "native.dylib") == prior["native_binary_sha256"], "native serial reference changed")
    native = Native(ANCESTOR / "native.dylib")
    pool = pool_library(args.pool)
    torch, metal = None, None
    if not args.cpu_only:
        import torch
        require(torch.__version__ == "2.10.0" and torch.mps.is_available()
                and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0", "exact Metal setup not available")
        torch.set_num_threads(1)
        metal = torch.mps.compile_shader((ANCESTOR / "select.metal").read_text())
    if args.fixture_only:
        print(json.dumps(measure(plan, native, pool, 2049, torch, metal, True), sort_keys=True))
        return
    results = [measure(plan, native, pool, width, torch, metal, False)
               for width in plan["replay_data"]["candidate_widths"]]
    report = {
        "lock_sha256": digest(BASE / "lock.json"),
        "runtime": {"platform": platform.platform(), "numpy": np.__version__,
                    "torch": torch.__version__ if torch is not None else None},
        "results": results,
        "gate": {
            "native_four_worker_primary": all(x["four_worker_vs_native_serial_median_ratio"] <= .75 for x in results[:2]),
            "metal_primary_both_supported_widths": {
                arm: all(x["gpu_crossovers"][arm]["passes"] for x in results[:2]) for arm in GPU
            } if torch is not None else None,
        },
    }
    with args.output.open("x") as f:
        f.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps(report["gate"], sort_keys=True))


if __name__ == "__main__":
    main()
