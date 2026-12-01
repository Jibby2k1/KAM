#!/usr/bin/env python3
"""Replay the archived generated fixtures and compare every numerical row without timing."""

import argparse
import json
from pathlib import Path

import failfast as frozen


def replay(args):
    args.work = args.work.resolve()
    archived = (args.work / "summary.json").read_bytes()
    result = json.loads(archived)
    manifest = (args.work / "manifest.json").read_bytes()
    assert result["manifest_sha256"] == frozen.digest(manifest)
    lock = json.loads(manifest)
    directory = Path(frozen.__file__).resolve().parent
    plan = json.loads(frozen.checked(directory / "protocol.json", frozen.PLAN_SHA))
    adaptive, solver_plan, prior, old_plan, _, _ = frozen.authenticated_modules(args, plan)
    early, early_sha = frozen.build_early_reject_solver(adaptive)
    assert all(lock[key] == value for key, value in frozen.get_lock_sources(plan, prior, early_sha).items())
    prior.thread_attestation(plan["timing"]["blas_threads"])
    old_metrics, old_overlap = prior.fixed_audit(args.repo, old_plan)
    replayed = set()
    for width, regime, seed in prior.cases(plan):
        key = prior.key_for(width, regime, seed)
        panel = prior.fixture(plan, width, regime, seed)
        assert prior.input_hash(panel) == lock["confirmation_inputs_sha256"][key]
        methods = frozen.methods_for(width, seed, plan, adaptive, solver_plan, prior, early)
        assessment = frozen.assess(plan, adaptive, solver_plan, prior, width, regime, seed, panel, methods, old_metrics, old_overlap)
        assert assessment == result["results"][str(width)]["numeric"][key], key
        replayed.add(key)
    assert len(replayed) == len(lock["confirmation_inputs_sha256"]) == 24
    return {"archived_summary_sha256": frozen.digest(archived), "archived_manifest_sha256": frozen.digest(manifest),
            "replayed_exact_fixture_hashes": len(replayed), "replayed_exact_numerical_rows": len(replayed),
            "timing_replayed": False, "protocol": plan["protocol"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "parent", "adaptive", "work"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("replay requires active assertions")
    print(json.dumps(replay(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
