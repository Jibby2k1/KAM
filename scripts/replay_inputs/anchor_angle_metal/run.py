#!/usr/bin/env python3
"""Benchmark exact CPU-completed Metal angle decisions on generated ready embeddings."""

from argparse import ArgumentParser
import ctypes
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from cpu_parent import Operators, bit_mismatches, boundaries, digest, generated, require


BASE = Path(__file__).resolve().parent
ARMS = (
    "cpp_host_ready_to_host_bits",
    "metal_fp32_resident_kernel_and_sync",
    "metal_fp32_device_ready_to_host_bits",
    "metal_raw_fp64_host_ready_to_host_bits",
)


class CPURepair:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.repair_and_pack
        self.function.argtypes = [ctypes.c_void_p] * 5 + [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.function.restype = ctypes.c_size_t

    def complete(self, states, item, output):
        pairs, width = item.shape
        require(states.flags.c_contiguous and states.shape == (pairs * 2,) and states.dtype == np.uint8,
                "unexpected Metal state shape")
        repaired = self.function(*(vector.ctypes.data for vector in item.vectors), item.radii.ctypes.data,
                                 pairs, width, item.radii.ndim == 2, states.ctypes.data, output.ctypes.data)
        require(repaired <= pairs * 2, "Metal produced a state outside the reject-accept-ambiguous alphabet")
        return repaired


class Metal:
    def __init__(self, torch):
        self.torch = torch
        self.lib = torch.mps.compile_shader((BASE / "shader.metal").read_text())

    def upload(self, item):
        host = (*item.vectors, item.radii)
        return tuple(self.torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to("mps") for x in host)

    def state_buffer(self, pairs):
        return self.torch.empty(pairs * 2, dtype=self.torch.uint8, device="mps")

    def dispatch(self, item, inputs, output):
        rows, width = item.shape
        kind = "rows" if item.radii.ndim == 2 else "scalar"
        kernel = getattr(self.lib, f"{kind}{width}")
        kernel(*inputs, output, threads=(rows * 2 * 32,), group_size=(256,))

    def return_states(self, item, inputs, output):
        self.dispatch(item, inputs, output)
        self.torch.mps.synchronize()
        return output.cpu().numpy()


def reference(ops, item, stats, verdict, algebra=True):
    ops.prepare_joint(item, stats)
    ops.decide(stats, algebra, verdict)


def check_cpu_repair(cpu, repair, item):
    rows, _ = item.shape
    original = np.empty(rows, dtype=np.uint8)
    expected = np.empty(rows, dtype=np.uint8)
    got = np.empty(rows, dtype=np.uint8)
    stats = np.empty((rows, 2, 5), dtype=np.float64)
    reference(cpu, item, stats, original)
    reference(cpu, item, stats, expected, algebra=False)
    require(np.array_equal(original, expected), "CPU algebra versus arcsin fixture mismatch")
    state = np.full(rows * 2, 2, dtype=np.uint8)
    require(repair.complete(state, item, got) == rows * 2 and np.array_equal(got, expected),
            "CPU repair-only fixture mismatch")
    state[0] = 3
    failed_closed = False
    try:
        repair.complete(state, item, got)
    except ValueError:
        failed_closed = True
    require(failed_closed, "invalid factor-state fixture should fail closed")


def parity(cpu, repair, metal, item, on_device):
    pairs, _ = item.shape
    stats = np.empty((pairs, 2, 5), dtype=np.float64)
    original = np.empty(pairs, dtype=np.uint8)
    exact = np.empty(pairs, dtype=np.uint8)
    reference(cpu, item, stats, original)
    if item.expected is not None:
        require(np.array_equal(original, item.expected), "frozen independent reference mismatch")
    gpu_buffer = metal.state_buffer(pairs)
    states = metal.return_states(item, on_device, gpu_buffer)
    repaired = repair.complete(states, item, exact)
    returned = states.reshape(-1, 2)
    ambiguous = returned == 2
    ref_bits = (original[:, None] >> np.arange(2, dtype=np.uint8)) & 1
    final_bits = (exact[:, None] >> np.arange(2, dtype=np.uint8)) & 1
    require(repaired == int(ambiguous.sum()), "reference repair did not consume every ambiguous factor")
    return {
        "pairs": pairs,
        "ambiguous_factor_counts": ambiguous.sum(axis=0).tolist(),
        "pre_repair_decisive_bit_mismatches": ((~ambiguous) & (returned != ref_bits)).sum(axis=0).tolist(),
        "post_repair_bit_mismatches": bit_mismatches(original, exact),
        "repair_only_bit_mismatches": (ambiguous & (final_bits != ref_bits)).sum(axis=0).tolist(),
    }


def benchmark(cpu, repair, metal, panel, devices, timing, seed):
    size, _ = panel[0].shape
    stats = np.empty((size, 2, 5), dtype=np.float64)
    verdict = np.empty(size, dtype=np.uint8)
    raw_states = metal.state_buffer(size)

    def run(arm, repetitions):
        for _ in range(repetitions):
            for item, cached in zip(panel, devices, strict=True):
                if arm == ARMS[0]:
                    reference(cpu, item, stats, verdict)
                    continue
                inputs = metal.upload(item) if arm == ARMS[3] else cached
                if arm == ARMS[1]:
                    metal.dispatch(item, inputs, raw_states)
                    metal.torch.mps.synchronize()
                else:
                    states = metal.return_states(item, inputs, raw_states)
                    repair.complete(states, item, verdict)

    for arm in ARMS:
        run(arm, 1)
    blocks = {arm: [] for arm in ARMS}
    orders = []
    rng = np.random.default_rng(seed)
    n = timing["repeat_panel"]
    for _ in range(timing["blocks"]):
        order = rng.permutation(ARMS).tolist()
        orders.append(order)
        for arm in order:
            start = perf_counter_ns()
            run(arm, n)
            blocks[arm].append((perf_counter_ns() - start) / (len(panel) * n * 1e6))
    ratios = {}
    for arm in ARMS[1:]:
        paired = [b / a for a, b in zip(blocks[ARMS[0]], blocks[arm], strict=True)]
        ratios[arm] = {"paired_ratios_to_cpu": paired, "paired_median_ratio_to_cpu": median(paired)}
    return {
        "elapsed_milliseconds_per_batch": blocks,
        "median_milliseconds_per_batch": {arm: median(t) for arm, t in blocks.items()},
        "paired_comparisons": ratios,
        "timing_order": orders,
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cpu-library", type=Path, required=True)
    cli.add_argument("--repair-library", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu-fixture-only", action="store_true")
    args = cli.parse_args()

    plan = json.loads((BASE / "protocol.json").read_bytes())
    lock = json.loads((BASE / "lock.json").read_bytes())
    for name, expected in lock["source_sha256"].items():
        require(digest(BASE / name) == expected, "registered code or source mismatch")
    expected = plan["materials"]
    parent_lock = BASE / "cpu-parent-lock.json"
    require(digest(parent_lock) == expected["parent_raw_cpu_lock_sha256"]
            and digest(args.cpu_library) == expected["frozen_cpu_library_sha256"], "CPU baseline mismatch")
    locked = json.loads(parent_lock.read_bytes())["source_sha256"]
    parent_names = {"angle.cc": "angle.cc", "prep.cc": "prep.cc", "fixture.py": "fixture.py",
                    "run.py": "cpu_parent.py", "protocol.json": "cpu-parent-protocol.json"}
    for name, local in parent_names.items():
        require(digest(BASE / local) == locked[name], "vendored CPU source closure mismatch")
    require(digest(args.repair_library) == lock["repair_library_sha256"], "repair library mismatch")
    cpu, repair = Operators(args.cpu_library), CPURepair(args.repair_library)
    config = plan["data"]
    edge = [boundaries(config["raw_boundary_seed"], width) for width in config["widths"]]
    require(all(item.shape[0] == config["boundary_pairs_per_width"] for item in edge), "boundary fixture shape mismatch")
    for item in edge:
        check_cpu_repair(cpu, repair, item)
    if args.cpu_fixture_only:
        print("Exact CPU repair, all-boundary raw fixture, and invalid-state fail-closed checks passed.")
        return

    import torch

    require(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0", "offline process must disable automatic CPU fallback")
    require(torch.__version__ == expected["torch_version"] and torch.mps.is_available(), "locked local Metal unavailable")
    torch.set_num_threads(1)
    metal = Metal(torch)
    parity_edges = []
    for item in edge:
        device = metal.upload(item)
        parity_edges.append({"width": item.shape[1], **parity(cpu, repair, metal, item, device)})
    tests = []
    for width in config["widths"]:
        for count in config["paired_batch_sizes"]:
            panel = [generated(seed, width, count, epsilon, mode) for seed, epsilon, mode in config["generated_panels"]]
            gpu_panel = [metal.upload(item) for item in panel]
            torch.mps.synchronize()
            checks = [parity(cpu, repair, metal, item, gpu) for item, gpu in zip(panel, gpu_panel, strict=True)]
            timing = benchmark(cpu, repair, metal, panel, gpu_panel, plan["timing"],
                               plan["timing"]["order_seed"] + width + count)
            tests.append({"width": width, "batch": count, "fidelity_by_generated_panel": checks, "timing": timing})
            del panel, gpu_panel
            torch.mps.empty_cache()
    seen = [check for row in tests for check in row["fidelity_by_generated_panel"]] + parity_edges
    require(sum(sum(row["ambiguous_factor_counts"]) for row in parity_edges) > 0, "boundary guard was not exercised")
    fidelity = all(item["post_repair_bit_mismatches"] == [0, 0] for item in seen)
    largest_rows = [row for row in tests if row["batch"] == max(config["paired_batch_sizes"])]
    threshold = .90
    decisions = {arm: fidelity and all(
        row["timing"]["paired_comparisons"][arm]["paired_median_ratio_to_cpu"] <= threshold for row in largest_rows
    ) for arm in ARMS[2:]}
    report = {
        "workflow_lock_sha256": digest(BASE / "lock.json"),
        "runtime": {"platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
                    "torch_mps_fallback_enabled": False},
        "comparison": tests,
        "boundary_fidelity": parity_edges,
        "checked_pairs_total": sum(item["pairs"] for item in seen),
        "cpu_bit_parity_passed": fidelity,
        "strict_high_batch_speed_gates": decisions,
        "numerical_scope": plan["decision"]["numerics"], "timing_scope": plan["timing"]["scope"],
    }
    with args.output.open("x") as out:
        out.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"cpu_bit_parity_passed": fidelity, "high_batch_speed_gates": decisions}, sort_keys=True))


if __name__ == "__main__":
    main()
