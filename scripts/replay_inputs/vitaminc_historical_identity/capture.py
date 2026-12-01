"""Run one sealed E158 transport pass without reading or emitting article content."""
from collections import Counter
import json
import time

from acquire import ROOT, MAX_SECONDS, BudgetStop, Runner, exclusive, hash_file, require, serialized
from prepare import load


def main():
    lock_path = ROOT / "receipts" / "execution-lock.json"
    lock = load(lock_path)
    for filename, sha in lock["code_commitments_sha256"].items():
        require(hash_file(ROOT / filename) == sha, "execution code changed after freeze")
    for filename, sha in lock["private_input_commitments_sha256"].items():
        require(hash_file(ROOT / "private" / filename) == sha, "private input changed after freeze")
    plan = load(ROOT / "private" / "request-plan.json")
    require(len(plan["screen"]) == lock["fresh_screen_batches"] == 40, "screen size differs")
    require(len(plan["screen"]) + len(plan["remaining"]) == lock["fresh_batches"], "fresh batch plan differs")
    require(not (ROOT / "private" / "attempts.jsonl").exists(), "capture already attempted")
    runner = Runner(lock)
    fresh = []
    batches_completed = Counter()
    batches_failed = Counter()
    projected = None
    decision = None
    passed = False

    def request_group(kind, inputs, phase):
        response = runner.get(kind, inputs)
        batches_completed[(phase, kind)] += 1
        if response is None:
            batches_failed[(phase, kind)] += 1
        else:
            fresh.append({"kind": kind, "inputs": inputs, "response": response})
        return response

    try:
        for step, (kind, inputs) in enumerate(plan["screen"], 1):
            ok = request_group(kind, inputs, "screen")
            failures = sum(batches_failed.values())
            if ok is None or step % 10 == 0:
                print(json.dumps({"stage": "transport_screen", "screen_batches_completed": step,
                                  "exhausted_batches": failures, **runner.counts()}, sort_keys=True), flush=True)
            if failures > 2:
                raise BudgetStop("transport_screen_failed_more_than_two_batches")
        spent = time.monotonic() - runner.started
        projected = round(spent + len(plan["remaining"]) * max(1, spent / len(plan["screen"])), 3)
        if projected > MAX_SECONDS:
            raise BudgetStop("transport_screen_projects_beyond_limit")
        passed = True
        print(json.dumps({"stage": "transport_screen_passed", "projected_total_seconds": projected,
                          **runner.counts()}, sort_keys=True), flush=True)
        for kind, inputs in plan["remaining"]:
            if request_group(kind, inputs, "primary") is None:
                raise BudgetStop("required_metadata_unresolved_after_permitted_retry")
        if batches_failed:
            raise BudgetStop("screen_batch_metadata_unresolved_after_permitted_retry")
        if runner.remaining() <= 0:
            raise BudgetStop("time_ceiling")
    except BudgetStop as failure:
        decision = str(failure)
    raw = ROOT / "private" / "captured-fresh-metadata.json"
    exclusive(raw, serialized(fresh))
    journal = ROOT / "private" / "attempts.jsonl"
    report = {
        **runner.counts(), "execution_lock_sha256": hash_file(lock_path),
        "fresh_capture_sha256": hash_file(raw), "journal_sha256": hash_file(journal) if journal.exists() else None,
        "planned_fresh_batches": lock["fresh_batches"], "cached_reused_batches": lock["reused_exact_query_envelopes"],
        "batch_complete_by_phase": {f"{p}/{k}": n for (p, k), n in batches_completed.items()},
        "batch_failures_by_phase": {f"{p}/{k}": n for (p, k), n in batches_failed.items()},
        "validated_fresh_response_batches": len(fresh),
        "projection_seconds": projected, "transport_screen_passed": passed,
        "official_metadata_transport_complete": decision is None, "stop_reason": decision,
        "identity_map_sealed": False, "roster_selected": False,
    }
    exclusive(ROOT / "receipts" / "transport.json", serialized(report))
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
