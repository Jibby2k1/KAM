#!/usr/bin/env python3
"""Verify exact top-k source closure and both paired benchmark scopes."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
PARALLEL = BASE.parent / "metal_exact_partial_rank_parallel"
RESULTS = BASE.parents[2] / "results/general_benchmarks_evidence_loss"
SERIAL_RESULT = "ld-generated-metal-exact-top128.json.gz"
PARALLEL_RESULT = "ld-generated-metal-exact-top128-parallel.json.gz"
SERIAL_CPUS = ("cpu_published", "cpu_native")
PARALLEL_CPUS = ("published_single_cpu", "native_single_cpu", "native_2_workers", "native_4_workers")
SERIAL_ARMS = ("metal_heap_device_ready", "metal_heap_host_ready", "metal_tree_device_ready", "metal_tree_host_ready")
PARALLEL_ARMS = ("metal_tree_device_ready", "metal_tree_host_ready")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def check_sources():
    base = {name: BASE / name for name in ("native.cc", "select.metal", "run.py", "lock.json", "protocol.json")}
    base.update({
        "guard.py": BASE.parent / "rank_dispatch_crossover" / "guard_confirmed" / "run.py",
        "reference.py": BASE.parent / "debian_exact_partial_rank" / "run.py",
    })
    followup = {name: PARALLEL / name for name in ("pool.cc", "parallel_run.py", "protocol.json", "lock.json")}
    for source in (base, followup):
        for name, sha in read(source["lock.json"])["source_sha256"].items():
            require(digest(source[name].read_bytes()) == sha, f"Frozen source mismatch for {name}")
    return base, followup


def audit_result(directory, result):
    manifest = read(directory / "publication-manifest.json")
    for name, sha in manifest["source_sha256"].items():
        require(digest((directory / name).read_bytes()) == sha, f"Publication source mismatch for {name}")
    data = (RESULTS / result).read_bytes()
    require(digest(data) == manifest["compressed_sha256"], "Compressed receipt hash mismatch")
    original = gzip.decompress(data)
    require(digest(original) == manifest["expanded_sha256"], "Expanded receipt hash mismatch")
    return json.loads(original)


def pairs(clocks, arm, control):
    require(len(clocks[arm]) == len(clocks[control]) == 7, "Paired timing block count mismatch")
    return [test / base for test, base in zip(clocks[arm], clocks[control])]


def check_serial(package):
    clean, overlap, context = (package[name] for name in ("clean", "initial_fidelity_only", "run_context"))
    require(context["clean_phase"]["certificate_sha256"] == digest(encode(clean)), "Clean source receipt mismatch")
    require(context["possible_overlap_phase"]["certificate_sha256"] == overlap["original_report_sha256"],
            "Overlap receipt mismatch")
    require(clean["lock_sha256"] == overlap["source_lock_sha256"] == digest((BASE / "lock.json").read_bytes()),
            "Measured protocol source mismatch")
    require(clean["exact_fixture_rows_each_arm"] == overlap["exact_fixture_rows_each_arm"]
            and all(count == 96 for count in clean["exact_fixture_rows_each_arm"].values()), "fixture counts mismatch")
    measured = [{key: row[key] for key in ("candidates", "queries_per_batch", "exact_generated_rows_per_arm")}
                for row in clean["comparison"]]
    require(measured == overlap["matched_measured_rows_by_shape"]
            and sum(row["exact_generated_rows_per_arm"] for row in measured) == 108, "panel parity counts mismatch")
    for cell, receipt in zip(clean["comparison"], context["scoped_route_results"]):
        clocks = cell["elapsed_blocks_ms"]
        require({key: median(values) for key, values in clocks.items()} == cell["arms_median_ms"], "Medians mismatch")
        passed = []
        for arm in SERIAL_ARMS:
            item = cell["gpu_gate"][arm]
            crosses = []
            for control in SERIAL_CPUS:
                ratios = pairs(clocks, arm, control)
                count = sum(x <= .85 for x in ratios)
                stored = item["comparisons"][control]
                require(stored == {"paired_ratios": ratios, "paired_median_ratio": median(ratios),
                                   "blocks_meeting_15pct": count}, "Serial paired statistics mismatch")
                crosses.append(median(ratios) <= .85 and count >= 6)
            require(item["crossover"] == all(crosses), "Serial GPU gate mismatch")
            if all(crosses):
                passed.append(arm)
        require(set(passed) == set(receipt["passing_routes"]), "Scoped route register mismatch")
    require(clean["all_supported_shape_gpu_gates"] == dict.fromkeys(SERIAL_ARMS, False)
            and not clean["native_cpu_gate"], "Serial adoption gate mismatch")
    return clean


def check_parallel(result, clean):
    lock = (PARALLEL / "lock.json").read_bytes()
    require(result["lock_sha256"] == digest(lock), "Parallel measured lock mismatch")
    plan = read(PARALLEL / "protocol.json")
    require(plan["ancestor"]["registered_clean_result_sha256"] == digest(encode(clean))
            and plan["ancestor"]["lock_sha256"] == digest((BASE / "lock.json").read_bytes()),
            "Ancestor protocol commitments changed")
    rows = result["results"]
    require(sum(row["exact_rows_per_arm"] for row in rows) == 96, "Fresh CPU worker panel mismatch")
    for cell in rows:
        clocks = cell["paired_blocks_ms"]
        require({key: median(values) for key, values in clocks.items()} == cell["batch_medians_ms"], "CPU worker medians mismatch")
        cpu_ratio = median(pairs(clocks, "native_4_workers", "native_single_cpu"))
        require(cpu_ratio == cell["four_worker_vs_native_serial_median_ratio"], "CPU worker ratio mismatch")
        for arm in PARALLEL_ARMS:
            item = cell["gpu_crossovers"][arm]
            crosses = []
            for control in PARALLEL_CPUS:
                ratios = pairs(clocks, arm, control)
                count = sum(x <= .85 for x in ratios)
                require(item["comparisons"][control] == {"median_paired_ratio": median(ratios), "qualifying_blocks": count},
                        "GPU vs precise CPU control mismatch")
                crosses.append(median(ratios) <= .85 and count >= 6)
            require(not item["passes"] and not all(crosses), "CPU-worker crossover gate mismatch")
    require(all(row["four_worker_vs_native_serial_median_ratio"] <= .75 for row in rows[:2]), "Four-worker CPU gate mismatch")
    require(result["gate"] == {"native_four_worker_primary": True,
                               "metal_primary_both_supported_widths": dict.fromkeys(PARALLEL_ARMS, False)},
            "Worker comparison adoption gate mismatch")


def main():
    check_sources()
    clean = check_serial(audit_result(BASE, SERIAL_RESULT))
    check_parallel(audit_result(PARALLEL, PARALLEL_RESULT), clean)
    print("Both exact top-128 scopes, fidelity receipts and CPU/Metal speed decisions verified.")


if __name__ == "__main__":
    main()
