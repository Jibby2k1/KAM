#!/usr/bin/env python3
"""Verify signed source pins, paired CPU timing and sealed selection aggregates."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
RESULT = RESULTS / "ld-exact-full-rank-workers-debian.json.gz"
PRIOR_LOCK = BASE.parent / "debian_exact_partial_rank" / "real-lock.json"
PRIOR_RECEIPT = RESULTS / "ld-exact-partial-corpus-rank-debian.json"
PRIOR_NATIVE = BASE.parent / "metal_exact_partial_rank" / "native.cc"
PARTIAL = "previous_partial_serial"
SINGLE = "native_serial"
FULL = "full_hybrid_after_query_encoding"
REQUEST = "native_request_pool4"


def digest(value):
    return sha256(value).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_sources():
    plan = read(BASE / "protocol.json")
    lock = read(BASE / "lock.json")
    for name, checksum in lock["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == checksum, f"Frozen source mismatch for {name}")
    require(read(BASE / "planning-lock.json")["protocol_sha256"] ==
            digest((BASE / "protocol.json").read_bytes()), "Planning commitment mismatch")
    for path, key in ((PRIOR_LOCK, "prior_authorized_real_lock_sha256"),
                      (PRIOR_RECEIPT, "prior_signed_aggregate_sha256"),
                      (PRIOR_NATIVE, "prior_fp32_native_cpp_sha256")):
        require(digest(path.read_bytes()) == plan["source"][key], "Pinned ancestor does not match")
    return lock


def arithmetic(row):
    wall = row["wall_ms_by_block"]
    proc = row["process_cpu_ms_by_block"]
    require(all(len(v) == 7 for v in wall.values()) and all(len(v) == 7 for v in proc.values()),
            "Paired block cardinality mismatch")
    require({k: median(v) for k, v in wall.items()} == row["median_wall_ms_for_16_requests"], "Wall median mismatch")
    require({k: median([a / b for a, b in zip(proc[k], wall[k])]) for k in wall}
            == row["mean_active_cpu_cores_paired_median"], "Process CPU median mismatch")
    for k, stats in row["vs_previous_partial"].items():
        ratios = [a / b for a, b in zip(wall[k], wall[PARTIAL])]
        require(stats == {"paired_median_ratio": median(ratios), "paired_ratios": ratios,
                          "blocks_meeting_10pct": sum(ratio <= .9 for ratio in ratios)},
                "Outcome pairing arithmetic mismatch")
    require(row["ordered_rows_each_arm_verified"] == 16, "Exact row count mismatch")


def check_result(value):
    require(value["workflow_lock_sha256"] == digest((BASE / "lock.json").read_bytes()), "Observed workflow lock mismatch")
    require(value["protocol_sha256"] == digest((BASE / "protocol.json").read_bytes()), "Observed protocol mismatch")
    selection = value["selection_receipt"]
    require(selection["protocol_sha256"] == value["protocol_sha256"]
            and selection["request_cue_overlap_with_prior_panel"] == 0
            and selection["duplicate_new_requests_by_cue"] == 0
            and selection["model_outputs_before_selection"] == 0, "Incomplete pre-outcome request closure")
    require([row["selected_new_requests"] for row in selection["cutoffs"]] == [16, 16], "Sample size mismatch")
    require(value["native_dtype_fixture_rows"] == {"float32": 32, "float64": 32}, "Native fixture size mismatch")
    runtime = value["runtime"]
    require(runtime["torch_threads"] == runtime["torch_interop_threads"] == 1
            and all(item["num_threads"] == 1 for item in runtime["blas_runtime_limits"]), "Inner thread cap mismatch")
    data = value["cutoff_results"]
    require([row["candidate_width"] for row in data] == [37375, 37378], "Frozen banks changed")
    for cutoff in data:
        for batch in cutoff["coverage"].values():
            for scope in batch.values():
                arithmetic(scope)
    b1 = all(row["coverage"]["1"][FULL]["vs_previous_partial"][SINGLE]["paired_median_ratio"] <= 1.05 for row in data)
    require(b1 and value["b1_serial_no_more_than_5pct_regression"], "Batch-one companion gate mismatch")
    checks = {}
    for arm in (SINGLE, "native_final_pool2", "native_final_pool4", REQUEST):
        observed = [row["coverage"]["8"][FULL]["vs_previous_partial"][arm] for row in data]
        checks[arm] = b1 and all(x["paired_median_ratio"] <= .9 and x["blocks_meeting_10pct"] >= 6 for x in observed)
    require(checks == value["full_stage_adoption"] and checks == {
        SINGLE: False, "native_final_pool2": False, "native_final_pool4": False, REQUEST: True,
    }, "Registered full-stage decision mismatch")
    gemm = [row["cross_batch_score_diagnostic"] for row in data]
    require([row["different_fp32_bits"] for row in gemm] == [549068, 548712]
            and [row["different_dense_top128_rows"] for row in gemm] == [0, 1]
            and [row["different_hybrid_top128_rows"] for row in gemm] == [0, 1], "GEMM negative control mismatch")
    require(value["exact_output_gate"] and not value["relevance_or_protected_payloads_read"], "Final data scope mismatch")


def main():
    check_sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, checksum in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == checksum, f"Public supplement hash mismatch for {name}")
    packed = RESULT.read_bytes()
    require(digest(packed) == manifest["compressed_sha256"], "Compressed result changed")
    expanded = gzip.decompress(packed)
    require(digest(expanded) == manifest["expanded_sha256"], "Expanded result changed")
    check_result(json.loads(expanded))
    print("Signed source commitments, exact ranking gates, and paired CPU timings verified.")


if __name__ == "__main__":
    main()
