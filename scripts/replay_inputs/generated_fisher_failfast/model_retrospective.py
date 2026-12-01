#!/usr/bin/env python3
"""Apply the frozen early-exit rule to four published first-Ritz trace rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
ORIGINAL = RESULTS / "ld-generated-fisher-actual-model-summary.json"
ORIGINAL_MANIFEST = RESULTS / "ld-generated-fisher-actual-model-manifest.json"
ORIGINAL_SHA256 = "e1a48769cc99212d08a3d9720c0ee57221af49fd726d196311ca56851197d754"
ORIGINAL_MANIFEST_SHA256 = "738f94b7d30337505394e9aa83247db0438b3bc1f2565a6e10670a49f485ecb7"
RULE_PROTOCOL_SHA256 = "4d39b70046def92a5a215f1cc93bf13b3d5601355b6337fd57ce8a642edc4e47"
RULE_RUNNER_SHA256 = "6519116427d1dd9852bf45f2e9ea33f2029b1477c7b82c1c959bbf2b10cef810"


def checked(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path
    return raw


def analyze():
    plan = json.loads(checked(HERE / "protocol.json", RULE_PROTOCOL_SHA256))
    runner = checked(HERE / "failfast.py", RULE_RUNNER_SHA256)
    assert b"if step == 2 and ev[top-1] > 0.0 and 2 * ev[top] >= ev[top-1]:" in runner
    assert plan["locked_adaptive_config"] == {"max_range_steps": 6, "residual_cutoff": .0025}
    original = json.loads(checked(ORIGINAL, ORIGINAL_SHA256))
    checked(ORIGINAL_MANIFEST, ORIGINAL_MANIFEST_SHA256)
    assert original["manifest_sha256"] == ORIGINAL_MANIFEST_SHA256
    assert sorted(original["accepted_cases"]) == [["K1", "association"], ["K1", "transition"]]
    cells = {}
    for arm, cases in original["cases"].items():
        for task, case in cases.items():
            adaptive = case["adaptive"]
            first = adaptive["trial_history"][0]
            fourth = first["min_returned_ritz"]
            gap = first["rank_boundary_ritz_gap"]
            fifth = fourth - gap
            assert first["range_steps"] == 2 and fourth > 0 and 0 < fifth <= fourth
            assert abs(fifth / fourth - .5) > 1e-6
            early_decline = 2 * fifth >= fourth
            original_accepted = adaptive["decision"] == "accepted"
            assert original_accepted == (case["accepted_case_pass"] is True)
            cells[f"{arm}-{task}"] = {
                "first_range_steps": first["range_steps"], "first_rank_boundary_ritz_gap": gap,
                "first_ritz_fourth": fourth, "reconstructed_first_ritz_fifth": fifth,
                "reconstructed_first_ritz_ratio": fifth / fourth,
                "original_adaptive_decision": adaptive["decision"],
                "original_accepted_case_pass": case["accepted_case_pass"],
                "would_use_early_exact_fallback": early_decline,
                "would_lose_valid_adaptive_acceptance": early_decline and original_accepted,
                "would_retain_valid_adaptive_acceptance": not early_decline and original_accepted,
            }
    assert set(cells) == {f"{arm}-{task}" for arm in ("K1", "T1") for task in ("association", "transition")}
    return {
        "protocol": "kam-generated-fisher-early-fallback-four-traces-retrospective-v1",
        "scope": "Descriptive threshold replay on four published fixed-checkpoint cases with generated inputs. No numerical solve, model execution, tuning, or runtime measurement.",
        "original_summary_sha256": ORIGINAL_SHA256, "original_manifest_sha256": ORIGINAL_MANIFEST_SHA256,
        "frozen_rule_protocol_sha256": RULE_PROTOCOL_SHA256, "frozen_rule_runner_sha256": RULE_RUNNER_SHA256,
        "original_nonvacuous_solver_transfer_gate": original["nonvacuous_solver_transfer_gate"],
        "all_original_valid_adaptive_acceptances_retained": all(not case["would_lose_valid_adaptive_acceptance"] for case in cells.values()),
        "cases": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    print(json.dumps(analyze(), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
