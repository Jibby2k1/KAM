#!/usr/bin/env python3
"""Run a single-node, CPU-affined generated top-four oracle comparison."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys


STAGE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, contents):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(contents, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def affinity_evidence(expected):
    owner = sorted(os.sched_getaffinity(0))
    assert owner == expected, (owner, expected)
    masks = Counter()
    for task in Path("/proc/self/task").iterdir():
        try:
            masks[tuple(sorted(os.sched_getaffinity(int(task.name))))] += 1
        except ProcessLookupError:
            continue
    assert masks and set().union(*map(set, masks)) == set(expected)
    return {"process_cpus": owner, "thread_masks": [{"cpus": list(mask), "count": count} for mask, count in sorted(masks.items())]}


def cpu_topology(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    return {
        "cpu": cpu,
        "socket": int((root / "topology/physical_package_id").read_text()),
        "core": int((root / "topology/core_id").read_text()),
        "numa": [int(node.name[4:]) for node in root.glob("node[0-9]*")],
        "smt_siblings": (root / "topology/thread_siblings_list").read_text().strip(),
    }


def audit_guard(e):
    torch = e.torch
    probe = e.probe
    probe.fixture_random = torch.Generator().manual_seed(e.SMOKE_SEED)
    strict = torch.arange(64, dtype=torch.float32).view(1, 64)
    colliding = strict.clone()
    colliding[0, 60] = colliding[0, 59]
    nonfinite = strict.clone()
    nonfinite[0, 8] = float("nan")
    examples = [strict, torch._neg_view(strict), colliding, nonfinite, strict.repeat(1, 2)[:, ::2]]
    before = e.dispatch.copy()
    for scores in examples:
        probe.direct_pair(scores)
    delta = e.dispatch - before
    assert delta == {"specialized": 1, "layout fallback": 2, "tie fallback": 1, "nonfinite fallback": 1}, delta
    return dict(delta)


def fit_worker(args, lock):
    before_import = affinity_evidence(args.cpus)
    import fit_engine as e

    threads = len(args.cpus)
    runtime = {"python": platform.python_version(), "torch": str(e.torch.__version__), "numpy": e.np.__version__}
    assert runtime == lock["runtime"], runtime
    assert e.PROTOCOL == lock["protocol"]
    assert list(e.SEEDS) == lock["seeds"] and list(e.THREADS) == lock["threads"]
    assert list(e.ARMS) == lock["arms"] and e.REPETITIONS == lock["balanced_trials"]
    assert e.WARMUP == lock["warmup_updates"] and e.TIMED == lock["timed_updates"]
    assert e.torch.cuda.is_available() is False
    e.torch.set_num_interop_threads(1)
    e.study.configure(threads)
    assert e.torch.get_num_threads() == threads and e.torch.get_num_interop_threads() == 1
    e.load_selector(args.output / "select.so")

    test = args.action == "smoke"
    if test:
        assert args.seed == e.SMOKE_SEED == lock["smoke_seed"]
        guard_check = audit_guard(e)
    else:
        assert args.seed in e.SEEDS
    audit_updates = lock["smoke_updates"] if test else e.TOTAL
    data = e.payload(args.seed, lock["generated_byte_hashes"][str(args.seed)], steps=audit_updates)
    cached, state, audit_dispatch = e.audit(args.seed, data)
    assert sum(audit_dispatch.values()) == audit_updates

    row = {
        "seed": args.seed,
        "thread_count": threads,
        "interop_thread_count": e.torch.get_num_interop_threads(),
        "intraop_thread_count": e.torch.get_num_threads(),
        "runtime": runtime,
        "affinity_before_import": before_import,
        "affinity_after_audit": affinity_evidence(args.cpus),
        "audit_updates": audit_updates,
        "stepwise_bitwise_checks_vs_native": audit_updates * 2,
        "audit_guard_dispatch": audit_dispatch,
    }
    if test:
        row["guard_edge_fixture"] = guard_check
        write(args.output / f"smoke-{threads}t-{args.seed}.json", row)
        return

    wall = {arm: [] for arm in e.ARMS}
    cpu = {arm: [] for arm in e.ARMS}
    counts, loads, orders = Counter(), [], []
    order_blocks = list(permutations(e.ARMS)) * 2
    for repetition in range(e.REPETITIONS):
        order = order_blocks[(repetition + e.SEEDS.index(args.seed) + threads) % e.REPETITIONS]
        orders.append(order)
        loads.append(os.getloadavg()[0])
        for arm in order:
            wall_us, cpu_us, dispatch = e.measure(args.seed, arm, data, cached, state)
            wall[arm].append(wall_us)
            cpu[arm].append(cpu_us)
            counts.update(dispatch)

    assert sum(counts.values()) == e.TOTAL * e.REPETITIONS
    row.update(
        save_vs_native={arm: e.saving(wall["native"], wall[arm]) for arm in e.ARMS[1:]},
        incremental_oracle_vs_guarded=e.saving(wall["guarded"], wall["known_indices"]),
        wall_medians_us={arm: median(values) for arm, values in wall.items()},
        wall_samples_us=wall,
        process_cpu_samples_us=cpu,
        dispatch_counts=dict(counts),
        paired_block_orders=orders,
        node_load_1m_by_block=loads,
        bitwise_terminal_checks=sum(map(len, wall.values())),
        affinity_after_timings=affinity_evidence(args.cpus),
    )
    write(args.output / f"run-{threads}t-{args.seed}.json", row)
    print(args.seed, threads, row["wall_medians_us"], flush=True)


def controller(args, lock):
    assert platform.machine() == "x86_64"
    allocated = sorted(os.sched_getaffinity(0))
    assert len(allocated) == 2, allocated
    topology = [cpu_topology(cpu) for cpu in allocated]
    assert len({row["socket"] for row in topology}) == 1, topology
    assert len({row["core"] for row in topology}) == 2, topology
    assert topology[0]["numa"] == topology[1]["numa"], topology
    assert not any(args.output.glob("*.json")), "Choose a fresh output directory"
    test = args.action == "smoke"
    if not test:
        assert os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_CPUS_PER_TASK") == "2"
    job_seeds = [lock["smoke_seed"]] if test else lock["seeds"]
    rows = {}
    for seed_index, seed in enumerate(job_seeds):
        for threads in ((1, 2) if seed_index % 2 == 0 else (2, 1)):
            cpus = allocated[:threads]
            env = os.environ.copy()
            env.pop("PYTHONOPTIMIZE", None)
            env.update(
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS=str(threads),
                MKL_NUM_THREADS=str(threads),
                OPENBLAS_NUM_THREADS="1",
                OMP_DYNAMIC="FALSE",
                MKL_DYNAMIC="FALSE",
                OMP_PROC_BIND="FALSE",
                PYTHONDONTWRITEBYTECODE="1",
            )
            command = [
                "taskset", "-c", ",".join(map(str, cpus)), sys.executable, str(Path(__file__).resolve()),
                args.action, "--output", str(args.output), "--seed", str(seed), "--cpus", *map(str, cpus),
            ]
            subprocess.run(command, env=env, check=True)
            rows[f"{threads}t-{seed}"] = json.loads((args.output / f"{args.action}-{threads}t-{seed}.json").read_bytes())

    with Path("/proc/cpuinfo").open() as f:
        model = re.search(r"^model name\s*:\s*(.+)$", f.read(), flags=re.MULTILINE)[1]
    receipt = {
        "action": args.action,
        "manifest_sha256": digest(STAGE / "manifest.json"),
        "selector_binary_sha256": digest(args.output / "select.so"),
        "compiler_version": (args.output / "compiler.txt").read_text().splitlines()[0],
        "node": platform.node(), "cpu_model": model, "cpu_topology": topology,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "exclusive_node": False,
        "rows": rows,
    }
    if not test:
        for arm in ("known_indices", "guarded"):
            decisions = [row["save_vs_native"][arm] for row in rows.values() if row["thread_count"] == 2]
            assert len(decisions) == len(lock["seeds"])
            receipt[f"two_thread_{arm}_clears_jitter"] = all(row["clears_operational_jitter"] for row in decisions)
            receipt[f"two_thread_{arm}_clears_jitter_and_practical_floor"] = all(
                row["clears_operational_jitter"] and row["fraction_of_native_wall_median"] >= lock["practical_floor_fraction"]
                for row in decisions
            )
    write(args.output / "summary.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "run"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--cpus", type=int, nargs="+")
    args = p.parse_args()
    args.output = args.output.resolve()
    lock = json.loads((STAGE / "manifest.json").read_bytes())
    assert digest(STAGE / "sources.sha256") == lock["source_lock_sha256"]
    if args.seed is None:
        controller(args, lock)
    else:
        fit_worker(args, lock)


if __name__ == "__main__":
    main()
