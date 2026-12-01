#!/usr/bin/env python3
"""Verify source closure, compressed benchmark and both Metal fidelity phases."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-metal.json.gz"
CPU = "cpp_host_ready_to_host_bits"
KERNEL = "metal_fp32_resident_kernel_and_sync"
DEVICE = "metal_fp32_device_ready_to_host_bits"
HOST = "metal_raw_fp64_host_ready_to_host_bits"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def check_sources():
    raw = BASE.parent / "anchor_angle_raw_e2e"
    source = {name: BASE / name for name in ("run.py", "repair.cc", "shader.metal", "protocol.json", "lock.json")}
    source.update({
        "angle.cc": BASE.parent / "anchor_angle_kernel" / "angle.cc",
        "fixture.py": BASE.parent / "anchor_uncertainty_angles" / "run.py",
        "prep.cc": raw / "prep.cc",
        "cpu_parent.py": raw / "run.py",
        "cpu-parent-protocol.json": raw / "protocol.json",
        "cpu-parent-lock.json": raw / "lock.json",
    })
    lock = json.loads(source["lock.json"].read_bytes())
    for name, sha in lock["source_sha256"].items():
        require(digest(source[name].read_bytes()) == sha, f"Frozen source mismatch for {name}")
    return source


def verify_data(data):
    clean, overlap, context = (data[key] for key in ("clean", "initial_fidelity_only", "run_context"))
    lock = digest((BASE / "lock.json").read_bytes())
    require(lock == clean["workflow_lock_sha256"] == overlap["workflow_lock_sha256"] == context["workflow_lock_sha256"],
            "phase source commitments disagree")
    require(context["clean_run"]["result_sha256"] == digest(encode(clean)), "exact clean phase hash mismatch")
    require(context["overlap_run"]["result_sha256"] == overlap["original_result_sha256"], "overlap provenance mismatch")
    ordinary = [{key: cell[key] for key in ("width", "batch", "fidelity_by_generated_panel")} for cell in clean["comparison"]]
    require(ordinary == overlap["ordinary_fidelity"] and clean["boundary_fidelity"] == overlap["boundary_fidelity"],
            "initial and clean fidelity disagree")
    require(clean["checked_pairs_total"] == overlap["checked_pairs_total"] == 495616
            and clean["cpu_bit_parity_passed"] and overlap["cpu_bit_parity_passed"], "source parity count mismatch")
    reports = [item for cell in ordinary for item in cell["fidelity_by_generated_panel"]]
    edges = clean["boundary_fidelity"]
    require(sum(item["pairs"] for item in reports + edges) == 495616, "fidelity panel count mismatch")
    require(all(all(record[name] == [0, 0] for name in (
        "post_repair_bit_mismatches", "pre_repair_decisive_bit_mismatches", "repair_only_bit_mismatches",
    )) for record in reports + edges), "factor bit parity mismatch")
    repairs = lambda rows: sum(sum(record["ambiguous_factor_counts"]) for record in rows)
    require(repairs(reports) == 451 and repairs(edges) == 7172, "physical repair path counts mismatch")
    qualified = []
    for cell in clean["comparison"]:
        timings = cell["timing"]["elapsed_milliseconds_per_batch"]
        require(all(len(values) == 7 for values in timings.values()), "timing order mismatch")
        require({key: median(values) for key, values in timings.items()} == cell["timing"]["median_milliseconds_per_batch"],
                "raw timing arithmetic mismatch")
        totals = {"width": cell["width"], "pairs_per_batch": cell["batch"], "paired_blocks": 7}
        for arm in (KERNEL, DEVICE, HOST):
            stored = cell["timing"]["paired_comparisons"][arm]
            ratios = [t / cpu for cpu, t in zip(timings[CPU], timings[arm])]
            require(ratios == stored["paired_ratios_to_cpu"] and median(ratios) == stored["paired_median_ratio_to_cpu"],
                    "paired timing arithmetic mismatch")
            if arm in (DEVICE, HOST):
                route = "device_ready_to_host" if arm == DEVICE else "host_ready_to_host"
                totals[route] = sum(r <= .90 for r in ratios)
        qualified.append(totals)
    require(qualified == context["clean_blocks_meeting_10pct_by_shape"], "clean block receipt mismatch")
    require([(q["device_ready_to_host"], q["host_ready_to_host"]) for q in qualified] ==
            [(0, 0), (0, 0), (0, 0), (7, 0)], "scoped crossover changed")
    require(clean["strict_high_batch_speed_gates"] == {DEVICE: False, HOST: False}, "registered all-shape gate changed")


def main():
    manifest = json.loads((BASE / "publication-manifest.json").read_bytes())
    for name, sha in manifest["supplement_source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == sha, f"Supplement source mismatch for {name}")
    check_sources()
    raw = RESULT.read_bytes()
    require(digest(raw) == manifest["gzip_sha256"], "compressed benchmark hash mismatch")
    expanded = gzip.decompress(raw)
    require(digest(expanded) == manifest["json_sha256"], "benchmark document hash mismatch")
    verify_data(json.loads(expanded))
    print("Metal source fingerprints, repeated fidelity and clean paired timings verified.")


if __name__ == "__main__":
    main()
