#!/usr/bin/env python3
"""Check the frozen sources and recompute the public paired benchmark summary."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
DEFAULT_KERNEL = BASE.parent / "anchor_angle_kernel" / "angle.cc"
FIXTURE = BASE.parent / "anchor_uncertainty_angles" / "run.py"
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-raw-cpu.json.gz"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def check_sources(kernel):
    lock = json.loads((BASE / "lock.json").read_bytes())["source_sha256"]
    source = {name: BASE / name for name in ("prep.cc", "run.py", "protocol.json", "lock.json")}
    source.update({"angle.cc": kernel, "fixture.py": FIXTURE})
    for name, expected in lock.items():
        require(digest(source[name].read_bytes()) == expected, f"Frozen source mismatch for {name}")
    return source


def check_report(report):
    require(report["workflow_lock_sha256"] == digest((BASE / "lock.json").read_bytes()), "run lock mismatch")
    rows = report["ordinary_panels"]
    widths = report["raw_boundary_fidelity"]
    require([(row["width"], row["batch"]) for row in rows] ==
            [(16, 4096), (16, 16384), (64, 4096), (64, 16384)], "registered evaluation shapes changed")
    require(sum(row["fidelity"]["pairs"] for row in rows) ==
            report["total_generated_panel_pairs"] == 368640, "ordinary fidelity counts invalid")
    require(sum(row["pairs"] for row in widths.values()) ==
            report["total_adversarial_raw_boundary_pairs"] == 4096, "edge fidelity counts invalid")
    fidelity = [row["fidelity"] for row in rows] + list(widths.values())
    for check in fidelity:
        require(all(bits == [0, 0] for bits in check["factor_bit_mismatches"].values()), "factor decision mismatch")
    for name in ("numpy_algebra", "joint_algebra"):
        require(sum(row["guarded_fallbacks"][name] for row in widths.values()) == 5120, "edge fallback count mismatch")
        require(sum(row["fidelity"]["guarded_fallbacks"][name] for row in rows) == 0, "ordinary fallback count mismatch")
    gates = {"numpy": [], "joint": []}
    all_joint_blocks = 0
    largest_numpy_blocks = None
    for row in rows:
        timings = row["timing"]["timing_blocks_milliseconds_each_batch"]
        require(all(len(values) == 9 for values in timings.values()), "timing block count mismatch")
        for prep in gates:
            reference, proposal = timings[prep + "_arcsin"], timings[prep + "_algebra"]
            ratios = [b / a for a, b in zip(reference, proposal)]
            summary = row["timing"][prep + "_same_preprocessing_algebra_vs_arcsin"]
            require(ratios == summary["block_ratios"] and median(ratios) == summary["median_ratio"],
                    "timing summary failed paired replay")
            gates[prep].append(median(ratios) <= .90)
            good = sum(ratio <= .90 for ratio in ratios)
            if prep == "joint":
                all_joint_blocks += good
            if prep == "numpy" and (row["width"], row["batch"]) == (64, 16384):
                largest_numpy_blocks = good
    require(largest_numpy_blocks == 0 and all_joint_blocks == 36, "all-block timing findings mismatch")
    require(report["decision"] == {
        "original_numpy_fidelity_gate_passes": True,
        "joint_fidelity_gate_passes": True,
        "original_numpy_primary_10pct_all_shapes_passes": all(gates["numpy"]),
        "joint_secondary_10pct_all_shapes_passes": all(gates["joint"]),
    }, "registered outcome did not reproduce")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--kernel-source", type=Path, default=DEFAULT_KERNEL,
                     help="alternate location of the identical locked angle.cc")
    args = cli.parse_args()
    manifest = json.loads((BASE / "publication-manifest.json").read_bytes())
    for name, expected in manifest["supplement_source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == expected, f"Published supplement source mismatch for {name}")
    check_sources(args.kernel_source)
    compressed = RESULT.read_bytes()
    require(digest(compressed) == manifest["gzip_sha256"], "compressed release mismatch")
    original = gzip.decompress(compressed)
    require(digest(original) == manifest["json_sha256"], "original aggregate mismatch")
    check_report(json.loads(original))
    print("Anchor-angle raw CPU benchmark source, report and paired decisions verified.")


if __name__ == "__main__":
    main()
