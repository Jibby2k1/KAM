#!/usr/bin/env python3
"""Check the sealed lexical scout aggregate, archived source scope, and release-safe hashes."""
import ast
from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def filehash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify():
    manifest = read(ROOT / "publication-manifest.json")
    assert manifest["fixture_passed"]
    for name, expected_digest in manifest["published_archive_files"].items():
        assert filehash(ROOT / name) == expected_digest
    source = ROOT / "scout-source.py"
    code = ast.parse(source.read_text())
    all_defs = {node.name: node for node in code.body if isinstance(node, ast.FunctionDef)}
    rank = all_defs["rank"]
    rank_projection_calls = [node for node in ast.walk(rank) if isinstance(node, ast.Call)
                             and isinstance(node.func, ast.Name) and node.func.id == "projection"]
    assert len(rank_projection_calls) == 1
    assert rank_projection_calls[0].args[1].value == "blind.json.gz"
    score_loader = all_defs["score"]
    stages = {node.func.id: node.lineno for node in ast.walk(score_loader) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Name) and node.func.id in ("projection", "witness_subset")}
    seal_calls = [node for node in ast.walk(score_loader) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == "accepted_seal"]
    assert {node.args[0].value for node in seal_calls} == {"typed", "ranks"}
    assert max(node.lineno for node in seal_calls) < stages["projection"] < stages["witness_subset"]
    lock = read(ROOT / "run-lock-public.json")
    result_path = ROOT.parents[2] / "results/general_benchmarks_evidence_loss/ld-debian-development-lexical-scout.json"
    result = read(result_path)
    expected = lock["cohort"]
    assert result["script_sha256"] == manifest["frozen_original_source_sha256"] == lock["script_sha256"]
    assert result["lock_sha256"] == manifest["frozen_original_run_lock_sha256"]
    frozen_verification = read(ROOT / "frozen-verification.json")
    assert frozen_verification["verified"] and frozen_verification["rank_boundary_ast"] and frozen_verification["subset_metrics_recomputed"]
    assert filehash(result_path) == manifest["frozen_aggregate_sha256"] == manifest["score_replay_sha256"] == frozen_verification["aggregate_sha256"]
    assert all(not key.startswith("/") for key in lock["dependencies"])
    assert not any(marker in source.read_text() for marker in ("/private/", "/Users/"))
    assert not any(marker in (ROOT / "run-lock-public.json").read_text() for marker in ("/private/", "/Users/"))
    assert result["natural_evaluation_catalogs_rows_and_outcomes_opened"] == result["models_fit_or_tested"] == 0
    assert result["labels_joined_after_rank_bytes_verified"]
    assert result["dependency_components"] == 1
    assert result["absent_class_status"] == result["ambiguous_class_status"] == "unenrolled"
    assert len(result["by_block"]) == expected["blocks"]
    assert sum(row["pairs"] for row in result["by_block"]) == expected["eligible"]
    assert sum(row["in_capture_disjoint_sensitivity"] for row in result["by_block"]) == 2
    assert len(result["timing"]["by_capture"]) == expected["captures"]
    for method in lock["ranking"]:
        assert sum(row["synthetic_joint_top_64_recovered"][method] for row in result["by_block"]) == result["all_eligible"]["recall_numerators"]["synthetic"][method]["joint"]["64"]
    for subset, dimension in (("all_eligible", "eligible"), ("role_disjoint_witness", "witness"),
                              ("capture_disjoint_role_disjoint_witness", "capture_disjoint_witness")):
        section = result[subset]
        total = section["pairs"]
        assert total == expected[dimension]
        assert all(value == total for slices in section["exact_controls"].values() for value in slices.values())
        for wording, methods in section["recall_numerators"].items():
            for method, slices in methods.items():
                for span, values in slices.items():
                    bins = section["rank_depth_bins"][wording][method][span]
                    assert sum(bins.values()) == total
                    running = 0
                    for depth in lock["k"]:
                        running += bins.get(str(depth), 0)
                        assert running == values[str(depth)]
                    assert running + bins.get("over_128", 0) == total
                for depth in map(str, lock["k"]):
                    assert slices["joint"][depth] <= min(slices["early"][depth], slices["late"][depth])
                    assert slices["joint"][depth] >= slices["early"][depth] + slices["late"][depth] - total
    gates = result["gates"]
    assert gates["synthetic_primary_joint_recovered"] == result["all_eligible"]["recall_numerators"]["synthetic"][lock["ranking"][0]]["joint"]["64"]
    assert gates["synthetic_primary_joint_total"] == expected["eligible"]
    assert gates["synthetic_primary_joint_recall_at_64_95pct"] == (100 * gates["synthetic_primary_joint_recovered"] >= 95 * expected["eligible"])
    assert gates["independent_nonliteral_shortlist_readiness"].startswith("unqualified")
    assert gates["learned_natural_scaling"].startswith("no-go")
    print(json.dumps({"aggregate_sha256": filehash(result_path), "verified": True,
                      "rank_boundary_ast": True, "subset_metrics_recomputed": True}, sort_keys=True))


if __name__ == "__main__":
    verify()
