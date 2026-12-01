#!/usr/bin/env python3
"""Check the public fixed-stream query-cache package and its exactness gate."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-balanced-query-embedding-lru.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    registered=read(ROOT/"publication-manifest.json")
    assert digest(RESULT)==registered["timed_aggregate_sha256"]
    for name,pin in registered["source_and_receipts_sha256"].items():
        assert digest(ROOT/name)==pin
    result=read(RESULT)
    lock=read(ROOT/"run-lock.json")
    screen=read(ROOT/"count-receipt.json")
    verification=read(ROOT/"verification.json")
    assert verification["aggregate_sha256"]==digest(RESULT)
    assert verification["verified_parity_and_replayed_paid_timings"]
    assert result["run_lock_sha256"]==screen["run_lock_sha256"]==digest(ROOT/"run-lock.json")
    assert result["count_receipt_sha256"]==digest(ROOT/"count-receipt.json")
    assert lock["code_sha256"]==digest(ROOT/"query_lru.py")
    assert result["numeric_envelope_sha256"]==lock["numeric_envelope_sha256"]
    assert result["stream_order_sha256"]==screen["stream_order_sha256"]
    n=result["exact_stream_request_count"]
    assert n==lock["request_count"]==724
    assert not screen["labels_read"] and result["labels_or_test_sources_opened"]==0
    assert result["warmup_cache_key_insertions"]==0 and screen["mps_value_screen_pass"]
    for capacity in lock["count_only_capacity_sensitivity"]:
        row=screen["counts_for_each_capacity"][str(capacity)]
        assert row["hits"]+row["misses"]==n
        assert row["peak_cached_texts"]<=capacity
        assert sum(o.get("hits",0) for o in row["by_cutoff"].values())==row["hits"]
    primary=screen["counts_for_each_capacity"][str(lock["timed_primary_capacity"])]
    assert primary["hits"]==509 and primary["misses"]==215 and primary["evictions"]==0
    assert len(result["paired_timings"])==3
    passes=True
    for row in result["paired_timings"]:
        live,cached=row["live"],row["cached"]
        assert live["latency"]["all"]["n"]==cached["latency"]["all"]["n"]==n
        assert cached["hits"]==primary["hits"] and cached["misses"]==primary["misses"]
        assert cached["latency"]["hit"]["n"]==cached["hits"] and cached["latency"]["miss"]["n"]==cached["misses"]
        assert isclose(row["cached_over_live_total_time_ratio"],
                       cached["total_synchronized_request_ms"]/live["total_synchronized_request_ms"])
        assert len(row["paired_same_batch1_bitwise_and_ranks"])==5
        passes&=all(x==n for x in row["paired_same_batch1_bitwise_and_ranks"].values())
        passes&=all(x==n for x in row["original_live_repetition_parity"].values())
    assert passes==verification["exact_live_cache_gate_pass"]==result["exact_live_cache_gate_pass"]
    print("Verified source pins, exact stream hit counts, timed parity and paired latency.")


if __name__=="__main__":
    assert __debug__
    main()
