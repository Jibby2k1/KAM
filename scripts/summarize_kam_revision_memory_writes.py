#!/usr/bin/env python3
"""Validate the registered write-cache timing margin across the three seeds."""

import argparse
from pathlib import Path

from audit_kam_natural_data import digest
from benchmark_kam_revision_memory_writes import ARMS, PROTOCOL, QUERIES, SEEDS, UNMASKED_PROTOCOL
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


def summarize(work, output, unmasked=False):
    raw, receipts = {}, {}
    for seed in SEEDS:
        path = work/f"revision-memory-write-{seed}.json"
        result = read(path)
        assert result["protocol"]==(UNMASKED_PROTOCOL if unmasked else PROTOCOL) and result["seed"]==seed
        assert result["verified_selected_record_identity_and_reference_logit_tolerance"]
        assert result["cases"]==67 and result["replays"]==5
        raw[path.stem]=digest(path)
        receipts[str(seed)]=result
    comparisons = {}
    for arm in ARMS:
        modes = ("cache_keys","cache_keys_and_energy") if arm=="radial" else ("cache_keys",)
        comparisons[arm] = {}
        for mode in modes:
            scenarios = {}
            for queries in QUERIES:
                cases = [r["results"][arm][str(queries)][mode] for r in receipts.values()]
                assert all(c["trials"]==335 for c in cases)
                scenarios[str(queries)] = {
                    "median_relative_saving_by_seed":[v["paired_median_speedup"] for v in cases],
                    "min_lower_bound":min(v["paired95"][0] for v in cases),
                    "max_upper_bound":max(v["paired95"][1] for v in cases),
                    "candidate_cpu_p50_us_by_seed":[v["write_and_read"]["p50_us"] for v in cases],
                    "candidate_cpu_p95_us_by_seed":[v["write_and_read"]["p95_us"] for v in cases],
                    "baseline_cpu_p50_us_by_seed":[r["results"][arm][str(queries)]["recompute_keys"]["write_and_read"]["p50_us"]
                                                   for r in receipts.values()],
                }
                if unmasked and mode == "cache_keys_and_energy":
                    scenarios[str(queries)]["norm_cache_only_saving_by_seed"] = [v["norm_cache_only_saving"] for v in cases]
                    scenarios[str(queries)]["norm_cache_only_bands"] = [v["norm_cache_only_paired95"] for v in cases]
            target = scenarios["4"]
            passed = min(target["median_relative_saving_by_seed"])>=.10 and target["min_lower_bound"]>0.
            comparisons[arm][mode]={"four_read_practical_gate":passed,"queries":scenarios}
    write_json(output,{
        "protocol":"kam-ld12-revision-write-cost-summary-v1","raw_sha256":raw,
        "verified_record_parity":True,"fit_seeds":SEEDS,"cpu_models":sorted({r["cpu"] for r in receipts.values()}),
        "minimum_practical_speedup":.10,"scenarios":comparisons,"common_unmasked_scoring":unmasked,
        "measurement_scope":"write and read using frozen encoded features; CPU memory, no I/O or backbone execution",
    })


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--unmasked",action="store_true")
    a=ap.parse_args()
    summarize(a.work,a.output,a.unmasked)
