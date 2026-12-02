"""Compare dispatch grouping while preserving the exact E465 objective."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from objective_e465 import BUCKETS, BatchSpec, calibration, evaluate, independent, layout, pack, source, sync, upload

MODES = ("source_chunk_max", "length_bucketed", "grouped_by_length")
SIZES = (1024, 5600)
ORDER = tuple(permutations(MODES)) * 2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def grouped(widths):
    batches = []
    previous = 0
    for upper in BUCKETS:
        rows = np.flatnonzero((widths > previous) & (widths <= upper)).astype(np.int64)
        if len(rows):
            batches.append(BatchSpec(rows, upper))
        previous = upper
    order = np.concatenate([x.rows for x in batches])
    require(np.array_equal(np.sort(order), np.arange(len(widths))), "e473-ordered-complete-grouped-plan")
    return tuple(batches)


def error(x, ref):
    loss_delta = abs(x[0]-ref[0])
    change = x[1]-ref[1]
    absolute = float(np.abs(change).max())
    norm = float(np.linalg.norm(change) / max(1e-4, np.linalg.norm(ref[1])))
    require(loss_delta <= 3e-12 and absolute <= 2e-11 and norm <= 2e-8, "e473-fp64-independent-parity")
    return {"objective_absolute": loss_delta, "gradient_absolute_max": absolute, "gradient_relative_l2": norm}


def allocated(device):
    return torch.cuda.memory_allocated() if device == "cuda" else 0


def panel(src, device):
    query = torch.from_numpy(src.query).to(device)
    loaded, costs = {}, {}
    for name in MODES:
        t0 = perf_counter()
        plan = grouped(src.width) if name == MODES[-1] else layout(src.width, name)
        t1 = perf_counter()
        host = pack(src, plan)
        t2 = perf_counter()
        before = allocated(device)
        loaded[name] = upload(host, device)
        sync(device)
        t3 = perf_counter()
        costs[name] = {"plan_s": t1 - t0, "pack_s": t2 - t1, "upload_or_alias_s": t3 - t2,
                       "resident_device_bytes": allocated(device) - before, "packed_host_bytes": sum(x.nbytes for x in host),
                       "batches": len(plan), "padded_slots": sum(len(x.rows)*x.width for x in plan) - len(src.key)}
    require(costs["length_bucketed"]["padded_slots"] == costs["grouped_by_length"]["padded_slots"],
            "e473-identical-physical-slots-for-bucketed-lanes")
    return query, loaded, costs


def fixture(device):
    tiny = source(14, 12)
    checked = {}
    q, lanes, _ = panel(tiny, device)
    expected = independent(tiny, tiny.matrix)
    for name in MODES:
        checked[name] = error(evaluate(q, lanes[name], tiny.matrix, device), expected)
    near = calibration(n=12)
    q, lanes, _ = panel(near, device)
    at_zero = independent(near, np.zeros_like(near.matrix))
    require(not np.any(at_zero[1]), "e473-analytic-zero-gradient")
    expected = independent(near, near.matrix)
    bound = float(np.linalg.norm(expected[1])**2/(.2))
    require(0 < bound < 1e-6, "e473-near-opt-default-certificate")
    costs = {name: error(evaluate(q, lanes[name], near.matrix, device), expected) for name in MODES}
    return {"tiny_per_list": checked, "near_opt": costs, "near_opt_gap_bound": bound}


def timing(n, device):
    src = source(n)
    q, lanes, setup = panel(src, device)
    resident = allocated(device)
    reference = evaluate(q, lanes[MODES[0]], src.matrix, device)
    parity = {name: error(evaluate(q, lane, src.matrix, device), reference) for name, lane in lanes.items()}
    for name in MODES:
        for _ in range(2):
            evaluate(q, lanes[name], src.matrix, device)
    measurements = {name: [] for name in MODES}
    gpu = {name: [] for name in MODES}
    for order in ORDER:
        for name in order:
            if device == "cuda":
                sync(device)
                torch.cuda.reset_peak_memory_stats()
                before = allocated(device)
            result = evaluate(q, lanes[name], src.matrix, device)
            measurements[name].append(result[2])
            if device == "cuda":
                top = torch.cuda.max_memory_allocated()
                gpu[name].append({"all_resident_peak_bytes": top, "extra_workspace_bytes": top-before,
                                  "mode_cache_plus_workspace_bytes": setup[name]["resident_device_bytes"]+top-before})
            error(result, reference)
    medians = {name: median(values) for name, values in measurements.items()}
    mad = {name: median(abs(x-medians[name]) for x in values)/medians[name] for name, values in measurements.items()}
    baseline = MODES[-1]
    comparison = {}
    for other in MODES[:-1]:
        ratios = [a/b for a,b in zip(measurements[other], measurements[baseline], strict=True)]
        speed, winning = median(ratios), sum(x>1 for x in ratios)
        comparison[other] = {"median_paired_speedup": speed, "wins": winning, "ratios": ratios,
                             "passes": speed>=1.10 and winning>=10 and max(mad[other],mad[baseline])<=.10}
    return {"rows": n, "candidate_count": len(src.key), "source_sha256": src.pin(), "parity": parity, "timings_s": measurements,
            "median_s": medians, "normalized_mad": mad, "setup": setup, "resident_device_bytes": resident,
            "gpu_memory_rounds": gpu, "comparison": comparison, "physical_gate": all(x["passes"] for x in comparison.values())}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fixture-only", action="store_true")
    args = p.parse_args()
    device = args.device
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = device == "cuda"
    if gpu:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1
                and "RTX PRO 6000" in torch.cuda.get_device_name(0), "e473-exact-one-authorized-rtx-device")
    began = perf_counter()
    checks = fixture(device)
    phases = []
    for n in () if args.fixture_only else SIZES:
        if gpu:
            torch.cuda.empty_cache()
        phases.append(timing(n, device))
    raw = (json.dumps({"study": "kam-e473-grouped-fp64-objective-v1", "generated_only": True,
                       "source_prospect_sha256": sha256(Path(__file__).with_name("PROSPECTIVE_E473.md").read_bytes()).hexdigest(),
                       "torch_version": str(torch.__version__), "device": torch.cuda.get_device_name(0) if gpu else "cpu",
                       "fixture": checks, "phases": phases, "application_s": perf_counter()-began},
                      sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    print(sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
