#!/usr/bin/env python3
"""Verify the frozen checkpoint-pair Fisher receipt using public hashes alone."""

from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / "results/general_benchmarks_evidence_loss"


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    assert digest(data) == expected, path.name
    return data


def main():
    if not __debug__:
        raise SystemExit("verification requires active assertions")
    protocol_sha = "e24c80c83a528b89d9775a4a783b2b7a54bb9cf8ed4835c6c59d5b97e8957ec1"
    manifest_sha = "738f94b7d30337505394e9aa83247db0438b3bc1f2565a6e10670a49f485ecb7"
    prefix = "ld-generated-fisher-actual-model"
    plan = json.loads(checked(HERE / "protocol.json", protocol_sha))
    manifest = json.loads(checked(RESULT / f"{prefix}-manifest.json", manifest_sha))
    result = json.loads(checked(RESULT / f"{prefix}-summary.json", "e1a48769cc99212d08a3d9720c0ee57221af49fd726d196311ca56851197d754"))
    attestation = json.loads(checked(RESULT / "ld-mixed-fisher-manifest.json", plan["frozen_checkpoint_attestation_sha256"]))
    assert manifest["protocol_sha256"] == protocol_sha and result["manifest_sha256"] == manifest_sha
    assert manifest["runner_sha256"] == digest((HERE / "actual_model.py").read_bytes())
    assert attestation["parent_manifest_sha256"] == plan["fit_manifest_sha256"]
    assert set(manifest["generated_inputs_sha256"]) == {"probe", "endpoint"}
    for group in manifest["generated_inputs_sha256"].values():
        assert set(group) == set(plan["tasks"])
    assert len({value for group in manifest["generated_inputs_sha256"].values() for value in group.values()}) == 4
    accepted = set()
    for arm, info in plan["arms"].items():
        pin = attestation["fit"][f'{arm}-{plan["checkpoint_seed"]}']
        assert pin["models"][str(plan["checkpoint_age"])] == manifest["weights_sha256"][arm] == info["weights_sha256"]
        assert pin["receipt"] == info["fit_receipt_sha256"]
        assert set(result["cases"][arm]) == set(plan["tasks"])
        for task, case in result["cases"][arm].items():
            assert max(case["operator_relative_errors"].values()) <= plan["operator_relative_error_limit"]
            accepted_flag = case["adaptive"]["decision"] == "accepted"
            assert accepted_flag == (case["accepted_case_pass"] is not None)
            if not accepted_flag:
                assert case["adaptive"]["decision"] == "exact_fallback" and case["certificate"] is None
                continue
            accepted.add((arm, task))
            observed = case["paired_heldout_response"]
            assert observed["heldout_episodes"] == plan["endpoint_recipe"]["episodes_per_task"]
            margin = plan["heldout_relative_mean_kl_equivalence_margin"]
            low, high = observed["paired_relative_kl95"]
            assert observed["kl_equivalence"] == (-margin <= low <= high <= margin)
            tail = case["certificate"]["exact_complement_lambda_max"]
            last = case["adaptive"]["trial_history"][-1]
            subspace = case["top_four_subspace"]
            certificate = (tail <= last["complement_upper_bound"] + 1e-12 and
                           subspace["normalized_projector_distance"] <= last["conditional_projector_error_upper"] + 1e-12)
            assert case["certificate"]["realized_certificate_valid"] == certificate
            passed = (case["rank_four_identified_at_registered_scale"] and certificate and
                      subspace["ld08_overlap"] >= .999 and subspace["normalized_invariance_residual"] <= .01 and
                      observed["kl_equivalence"])
            assert case["accepted_case_pass"] == passed
    assert accepted == set(map(tuple, result["accepted_cases"]))
    gate = ({a for a,_ in accepted} == set(plan["arms"]) and {t for _,t in accepted} == set(plan["tasks"]) and
            all(result["cases"][a][t]["accepted_case_pass"] for a,t in accepted))
    assert result["nonvacuous_solver_transfer_gate"] == gate is False
    print("Verified generated-input and public checkpoint pins, paired KL decisions, and the failed two-arm gate.")


if __name__ == "__main__":
    main()
