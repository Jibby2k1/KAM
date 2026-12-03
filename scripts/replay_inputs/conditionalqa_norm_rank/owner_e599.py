"""Auth-only E581/E583 owner replay with aggregate norm-bound release."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import util
from pathlib import Path
from time import perf_counter
import json
import os
import re
import resource
import sys
import zipfile

from threadpoolctl import threadpool_info, threadpool_limits

import certificate_e599 as work


ROOT = Path(__file__).resolve().parent
STUDY = "kam-conditionalqa-norm-rank-certificate-e599-v1"
E583 = "8bef006653e2b97ad88b5dae8be935e039030be5a343265fefd87a52a277de09"
E583_AGGREGATE = "95492dbc8f790e29100b69580fad995abf53dee025bcb9ad20cf2355669c422e"
E581_AGGREGATE = "7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740"
E581_RANK = "39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53"
E593_LEAN = "a1c63c0352355f43d3996511383185971fba9e4ca49c63a7dd590902089d2c20"
E584_OUTWARD = "2b80c31e30c3cd8f6b5015a06b14063ed443a915d6f07e776ffd895bce504d7a"
STAGE = {"PROSPECTIVE_E599.md", "README.md", "certificate_e599.py", "owner_e599.py",
         "outward.py", "fixture_e599.py", "verify_aggregate_e599.py", "GENERATED.safe.json"}


def manifest(folder, name, pin, expected=None):
    work.need(folder.is_absolute() and folder.resolve(strict=True) == folder and folder.is_dir(),
              "canonical_source_root")
    lock = folder / name
    work.need(lock.resolve(strict=True) == lock and 0 < lock.stat().st_size <= 16384, "bounded_source_lock")
    raw = lock.read_bytes()
    work.need(sha256(raw).hexdigest() == pin, "verified_source_manifest")
    members = {}
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ", 1)
        work.need(re.fullmatch(r"[A-Za-z0-9_.-]+", name) is not None and name not in members,
                  "bounded_distinct_source_member_paths")
        leaf = folder / name
        work.need(leaf.resolve(strict=True) == leaf and leaf.is_file() and 0 < leaf.stat().st_size <= 1048576
                  and sha256(leaf.read_bytes()).hexdigest() == digest, "verified_source_members")
        members[name] = digest
    work.need(expected is None or set(members) == expected, "exact_source_roster")
    return members


def parent_source(folder, config):
    source = manifest(folder, "E583_STAGE.sha256", E583)
    work.need("owner_e583" not in sys.modules and "capacity_e583" not in sys.modules,
              "fresh_verified_ancestor_modules")
    sys.path.insert(0, str(folder))
    try:
        spec = util.spec_from_file_location("owner_e583", folder / "owner_e583.py")
        owner = util.module_from_spec(spec)
        sys.modules[spec.name] = owner
        spec.loader.exec_module(owner)
        work.need(set(source) == owner.STAGE_FILES and
                  Path(owner.work.__file__).resolve() == folder / "capacity_e583.py",
                  "verified_e583_executable_source")
    finally:
        sys.path.pop(0)
    modules = owner.libs(config["e501_source"], config["e506_source"], config["e510_source"])
    return owner, modules, source


def verify_receipt(common, parent, source, owner):
    common.check(parent, {
        "study": owner.STUDY, "role": common.HELD, "stage_sha256": E583,
        "protocol_sha256": source["PROSPECTIVE_E583.md"], "e581_stage_sha256": owner.E581,
        "e581_aggregate_sha256": E581_AGGREGATE, "e580_rank_sha256": E581_RANK,
        "e501_stage_sha256": owner.E501, "e506_stage_sha256": owner.E506, "e510_stage_sha256": owner.E510,
        "all_target_labels_used_after_sealed_predictive_grade": True, "prior_predictive_gate_passed": False,
        "owner_local_only": True, "no_rows_ranks_scores_weights_winners_or_coordinates_emitted": True,
        "transductive_constructive_scope": True, "raw_or_capacity_prediction_claim": False,
        "no_official_test_opened": True,
    }, "e599_exact_e583_postpredictive_completion")
    common.check(parent["result"], {"pairs": 401, "endpoints": 802}, "e599_same_historical_twin_scope")
    raw = parent["result"]["proposals"]["raw_endpoint"]
    for cert, complete in ((raw["full"], 33), (raw["truncations"]["64"], 8)):
        common.check(cert, {
            "pairs": 401, "endpoints": 802, "status": "exact_full_roster_certificate",
            "both_support_sets_fit_at_5": 241,
            "positive_counts": {"direction": 401, "raw_strict": 401, "both_complete_at_5": complete,
                                "raw_strict_and_both_complete_at_5": complete},
        }, "e599_e583_fixed_capacity_context")


def source_twins(owner, common, scorer, grader, scope, config, parent):
    src, rank, ranking, _, gate = owner.authenticate_grade(common, grader, scope, config)
    pins = rank["source_pins"]
    work.need(not gate and pins == parent["e572_role_source_pins"], "same_committed_feature_roster_before_gold")
    ptr, qref, kref, vectors = owner.features(common, scorer, config, src, rank, ranking)
    gold = common.record(config["gold"], src["owner_gold_key_sha256"], private=True, cap=3 * common.MIB)
    joins = grader.owner_pairs(gold, src, ranking)
    twins = []
    for (i, j), (a, b), _, _ in joins:
        left, right = ptr[i:i + 2]
        twins.append(owner.work.Twin(vectors["query"][qref[[i, j]]], vectors["passage"][kref[left:right]], (a, b)))
    work.need(len(twins) == 401 and 2 * sum(len(t.keys) for t in twins) == rank["candidate_occurrences"],
              "whole_original_banks_rejoined")
    return tuple(twins), pins


def execute(a):
    started = perf_counter()
    code = manifest(ROOT, "E599_STAGE.sha256", a.stage_sha256, STAGE)
    work.need(code["outward.py"] == E584_OUTWARD and Path(work.o.__file__).resolve() == ROOT / "outward.py",
              "exact_inherited_outward_limb_helper")
    cfg = a.e583_config
    metadata = cfg.stat()
    work.need(cfg.is_absolute() and cfg.resolve(strict=True) == cfg and cfg.is_file() and
              metadata.st_uid == os.getuid() and not metadata.st_mode & 0o077 and 0 < metadata.st_size <= 16384,
              "bounded_owner_only_configuration")
    config = json.loads(cfg.read_bytes())
    owner, modules, source = parent_source(a.e583_source, config)
    work.need(set(config) == owner.CONFIG and config["e581_aggregate_sha256"] == E581_AGGREGATE and
              config["rank_sha256"] == E581_RANK, "fixed_e581_grade_and_blind_rank")
    common, scorer, grader, scope = owner.predictive(config["e581_stage"])
    work.need(common.record(cfg, None, private=True, cap=16384) == config, "configuration_stable")
    parent = common.record(a.e583_aggregate, E583_AGGREGATE)
    verify_receipt(common, parent, source, owner)
    with threadpool_limits(limits=2):
        threads = threadpool_info()
        work.need(threads and all(0 < r["num_threads"] <= 2 for r in threads), "two_cpu_thread_cap")
        twins, pins = source_twins(owner, common, scorer, grader, scope, config, parent)
        exact, raw, dense = modules
        _, panel, total = owner.work.panels(twins, exact, raw)
        work.need(panel.dims == 384 and len(twins) == 401 and len(panel.q) == 802 and
                  panel.m == parent["result"]["raw_constraints"] and total == parent["result"]["candidate_occurrences"] and
                  dense.COMPARISON_LIMIT == work.MAX_COMPARISONS, "exact_e583_geometry_and_e510_limit")
        comparison_count = 2 * sum(len(a) * len(b) for a, b in panel.exclusive)
        if comparison_count <= work.MAX_COMPARISONS:
            result = work.analyze(panel)
            work.need(result["registered_signed_comparisons"] == comparison_count, "whole_exclusive_raw_coverage")
        else:
            result = {"status": "unresolved_comparison_cap", "registered_signed_comparisons": comparison_count}
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = int(usage * (1 if sys.platform == "darwin" else 1024))
    elapsed = perf_counter() - started
    work.need(elapsed < 480 and rss <= 4 * 1024**3, "whole_wall_and_rss_caps")
    receipt = {
        "study": STUDY, "stage_sha256": a.stage_sha256, "protocol_sha256": code["PROSPECTIVE_E599.md"],
        "role": common.HELD, "e583_stage_sha256": E583, "e583_aggregate_sha256": E583_AGGREGATE,
        "e581_stage_sha256": owner.E581, "e581_aggregate_sha256": E581_AGGREGATE, "e580_rank_sha256": E581_RANK,
        "e572_role_source_pins": pins, "e593_lean_sha256": E593_LEAN, "e584_outward_sha256": E584_OUTWARD,
        "pairs": 401, "endpoints": 802, "completed_dual_parent_custody_before_supports": True,
        "native_data_owner_local_only": True, "original_publisher_test_opened": False,
        "no_private_rows_weights_features_residuals_or_scores_emitted": True, "no_model_fit_or_prediction": True,
        "norm_conditional_capacity_only": True, "ranking_completion_outside_scope": True,
        "workload_capped": True, "cpu_threads_max": max(r["num_threads"] for r in threads),
        "peak_resident_bytes": rss, "wall_seconds": elapsed, "result": result,
    }
    return common.release(a.output, "norm-rank.safe.json", receipt)


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("e583-source", "e583-config", "e583-aggregate", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage-sha256", required=True)
    try:
        print(execute(p.parse_args()))
    except (AttributeError, ValueError, TypeError, KeyError, OverflowError, OSError, RuntimeError,
            ImportError, zipfile.BadZipFile):
        raise SystemExit("e599-exact-source-or-norm-certificate-admission-stop") from None


if __name__ == "__main__":
    main()
