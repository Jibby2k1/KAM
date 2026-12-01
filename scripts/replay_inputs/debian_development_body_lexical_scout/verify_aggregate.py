#!/usr/bin/env python3
"""Verify frozen public artifacts and the paired body's aggregate arithmetic."""
import ast
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def load(name):
    return json.loads((ROOT / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = load("publication-manifest.json")
    for name, pin in manifest["source_files_sha256"].items():
        assert digest(ROOT / name) == pin
    path = REPO / "results/general_benchmarks_evidence_loss/ld-debian-development-body-lexical-scout.json"
    assert digest(path) == manifest["aggregate_sha256"] == manifest["independent_score_readback_sha256"]
    result = json.loads(path.read_bytes())
    lock, seal, prep = (load(name) for name in ("run-lock.json", "rank-seal.json", "preparation-receipt.json"))
    assert seal["lock_sha256"] == prep["lock_sha256"] == result["lock_sha256"] == digest(ROOT / "run-lock.json")
    assert seal["preparation_sha256"] == digest(ROOT / "preparation-receipt.json")
    assert result["build_sha256"] == lock["script_sha256"] == digest(ROOT / "body_scout.py")
    assert result["sealed_new_rank_sha256"] == seal["rank_bytes_sha256"]
    assert result["frozen_profile_and_lexical_methods_unchanged"] and result["all_counts_descriptive_for_one_block"]
    n = result["paired_cases"]
    assert n == lock["body_query_count"] == prep["body_qualified_case_count"] == 163
    assert result["verbatim_request_rank_records_reproduced_exactly"] == 2 * n
    for counts in result["exact_registry_counts"].values():
        assert set(counts.values()) == {n}
    for method in lock["method"]:
        body = result["body_only_query_recall"][method]
        synthetic = result["old_synthetic_recall_on_same_cases"][method]
        for k in map(str, lock["depths"]):
            counts = result["body_against_synthetic_joint_discordance"][method][k]
            assert sum(counts.values()) == n
            assert body["joint"][k] == counts["both"] + counts["body_only"]
            assert synthetic["joint"][k] == counts["both"] + counts["synthetic_only"]
            assert body["joint"][k] <= min(body["early"][k], body["late"][k])
    source = ast.parse((ROOT / "body_scout.py").read_text())
    methods = {node.name: node for node in source.body if isinstance(node, ast.FunctionDef)}
    projection_args = [node.args[-1].value for node in ast.walk(methods["rank"])
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "projection"]
    assert set(projection_args) == {"banks.json.gz", "blind-queries.json.gz"}
    assert all(result[key] == 0 for key in ("semantic_encoders_fit", "models_fit_or_evaluated", "natural_evaluation_catalogs_rows_or_outcomes_opened"))
    print("Paired scout archive, rank input scope, and aggregate verified.")


if __name__ == "__main__":
    assert __debug__
    verify()
