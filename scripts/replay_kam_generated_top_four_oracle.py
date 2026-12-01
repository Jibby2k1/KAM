#!/usr/bin/env python3
"""Verify, rebuild, or explicitly retime the frozen generated CPU oracle replay."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "results/general_benchmarks_evidence_loss"
SOURCE = REPO / "scripts/replay_inputs/generated_top_four_oracle"
NAME = "ld-generated-top-four-oracle"
RECEIPTS = {
    "manifest": "bf38b8585d01efd99cf078a45c1c919125ee555bc4f56bd6f49a4c550c094c56",
    "summary": "6234df781964cf4cd187b8521dba642de1c2deaa486e67b4a7575d0ed928df13",
}
ARCHIVED_SOURCES = {
    "probe.py": "probe.py",
    "select.cpp": "select.cpp",
    "replay.py": "oracle_fit_replay.py",
}
REPO_SOURCES = {
    "fixed_branch_study": "scripts/kam_native_support_study.py",
    "fixed_architecture": "scripts/kam_native_support_fixture.py",
    "exact_router": "kam/memory/routers.py",
}
ORIGINAL_PROBE = "/private/tmp/kam-dec01/small_exact_top_four/probe.py"
SDK = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def savings(reference, candidate):
    deltas = [a - b for a, b in zip(reference, candidate)]
    center = median(deltas)
    mad = median(abs(value - center) for value in deltas)
    positive = sum(value > 0 for value in deltas)
    return {
        "by_paired_block_us": deltas,
        "median_us": center,
        "paired_saving_MAD_us": mad,
        "positive_blocks": positive,
        "clears_operational_jitter": center > 2 * mad and positive >= 9,
        "fraction_of_native_wall_median": center / median(reference),
    }


def verify_archive(code_root):
    receipts = {}
    for name, expected in RECEIPTS.items():
        path = ARCHIVE / f"{NAME}-{name}.json"
        require(digest(path) == expected, f"Original {name} hash differs")
        receipts[name] = json.loads(path.read_bytes())
    manifest, result = receipts["manifest"], receipts["summary"]
    require(result["manifest_sha256"] == RECEIPTS["manifest"], "Broken receipt link")
    require(result["protocol"] == manifest["protocol"], "Protocol differs")
    for key, name in ARCHIVED_SOURCES.items():
        require(digest(SOURCE / name) == manifest["sources"][key], f"Archived {name} hash differs")
    for key, name in REPO_SOURCES.items():
        require(digest(code_root / name) == manifest["sources"][key], f"Code root {name} hash differs")

    arms = manifest["arms"]
    trials = manifest["balanced_trials"]
    updates = manifest["warmup"] + manifest["timed_steps"]
    expected_orders = Counter(list(permutations(arms)) * 2)
    require(set(result["threads"]) == {str(thread) for thread in manifest["threads"]}, "Thread cohorts differ")
    require(result["arm_checks_per_thread_seed"] == 2 * updates, "Stepwise count differs")
    for thread, cohort in result["threads"].items():
        require(set(cohort) == {str(seed) for seed in manifest["seeds"]}, f"Seed cohorts differ for {thread}")
        for seed, row in cohort.items():
            label = f"thread={thread}, seed={seed}"
            require(row["audit_updates"] == updates and row["timed_end_state_parity"], f"Parity receipt failed for {label}")
            require(Counter(map(tuple, row["balanced_arm_order"])) == expected_orders, f"Arm orders differ for {label}")
            for samples in (row["wall_samples_us"], row["process_cpu_samples_us"]):
                require(set(samples) == set(arms), f"Sample arms differ for {label}")
                require(all(len(values) == trials for values in samples.values()), f"Sample counts differ for {label}")
            wall = row["wall_samples_us"]
            require(row["wall_medians_us"] == {a: median(wall[a]) for a in arms}, f"Wall medians differ for {label}")
            for arm in arms[1:]:
                require(row["savings_vs_native"][arm] == savings(wall["native"], wall[arm]), f"Native deltas differ for {label}, {arm}")
            require(row["incremental_ceiling_over_guarded"] == savings(wall["guarded"], wall["known_indices"]), f"Oracle deltas differ for {label}")
    passes = all(row["savings_vs_native"]["known_indices"]["clears_operational_jitter"] for row in result["threads"]["2"].values())
    require(result["two_thread_oracle_clears_jitter"] == passes, "Final two-thread gate differs")
    return manifest


def call_replay(code_root, work, action):
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (code_root, code_root / "scripts"))),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, str(work / "oracle_fit_replay.py"), action, str(work)], cwd=code_root, env=env, check=True)


def relocated_source(work):
    original = (SOURCE / "oracle_fit_replay.py").read_bytes()
    old = f"PROBE = Path({ORIGINAL_PROBE!r})".encode()
    new = f"PROBE = Path({str(work / 'probe.py')!r})".encode()
    require(original.count(old) == 1, "Original probe path occurrence differs")
    return original.replace(old, new)


def prepare(code_root, work, sdk, manifest):
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "Exact binary rebuild requires arm64 macOS")
    require(sdk.is_dir(), f"macOS 26.5 SDK unavailable at {sdk}; pass --sdk with its path")
    work.mkdir(parents=True, exist_ok=False)
    for name in ("probe.py", "select.cpp"):
        shutil.copyfile(SOURCE / name, work / name)
    (work / "oracle_fit_replay.py").write_bytes(relocated_source(work))

    # Preserve the historical Mach-O install ID to reproduce the original binary bytes.
    binary = work / "select.dylib"
    command = [
        "xcrun", "clang++", "-O3", "-std=c++17", "-dynamiclib", "-isysroot", str(sdk),
        str(work / "select.cpp"), "-install_name", str(Path(ORIGINAL_PROBE).with_name("select.dylib")), "-o", str(binary),
    ]
    subprocess.run(command, check=True)
    require(digest(binary) == manifest["sources"]["select.dylib"], "Rebuilt binary hash differs from original; check SDK and Apple clang 21.0.0 (clang-2100.1.1.101)")
    call_replay(code_root, work, "freeze")
    verify_prepared(work, manifest)


def verify_prepared(work, original):
    frozen = json.loads((work / "manifest.json").read_bytes())
    expected_sources = original["sources"] | {"replay.py": digest(work / "oracle_fit_replay.py")}
    for name in ("probe.py", "select.cpp", "select.dylib"):
        require(digest(work / name) == original["sources"][name], f"Prepared {name} hash differs")
    require((work / "oracle_fit_replay.py").read_bytes() == relocated_source(work), "Prepared replay source differs beyond the probe path")
    require(frozen == (original | {"sources": expected_sources}), "Fresh manifest differs beyond the probe path, including possibly the generated inputs")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Verification uses the Python standard library. Preparation was checked with Python 3.11, "
            "PyTorch 2.10.0, NumPy 2.4.6, Apple clang 21.0.0, and the macOS 26.5 SDK. "
            "Use the same Python environment and --work path for preparation and timing."
        ),
    )
    parser.add_argument("action", choices=("verify", "prepare", "run"), help="verify archived hashes/aggregate, rebuild and freeze without timing, or explicitly retime")
    parser.add_argument("--work", type=Path, help="fresh directory for prepare and the same directory for run")
    parser.add_argument("--code-root", type=Path, default=REPO, help="checkout containing the pinned model code (base f2fe102b)")
    parser.add_argument("--sdk", type=Path, default=SDK, help="path to the Apple macOS 26.5 SDK for exact rebuilding")
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    manifest = verify_archive(code_root)
    if args.action == "verify":
        print("Original hashes, aggregate statistics, and code pins verified.")
        return
    require(args.work is not None, "--work is required for prepare and run")
    work = args.work.resolve()
    if args.action == "prepare":
        prepare(code_root, work, args.sdk.resolve(), manifest)
        print(f"Exact binary and generated input hashes verified in {work}. No timings run.")
        return
    require(not (work / "result.json").exists(), f"Existing replay result in {work}")
    verify_prepared(work, manifest)
    call_replay(code_root, work, "run")


if __name__ == "__main__":
    main()
