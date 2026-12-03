"""Owner-local minimum-norm certificate over the sealed E581/E583 feature geometry."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
import json
import os
import re
import resource
import sys
import zipfile
from fractions import Fraction

from threadpoolctl import threadpool_info, threadpool_limits

import dual_e604 as method
import upper_e604


ROOT = Path(__file__).resolve().parent
STUDY = "kam-e604-conditionalqa-unrestricted-minimum-norm-v1"
E599 = "26921828620168a8bbf7e0d6cdf09e1da945548645b3c44421576986f6b49a6f"
FILES = {"PROSPECTIVE_E604.md", "README.md", "dual_e604.py", "owner_e604.py", "upper_e604.py",
         "fixture_e604.py", "GENERATED.safe.json"}


def manifest(root, name, expected_hash, expected_files=None):
    method.need(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir(), "canonical_source_root")
    file = root / name
    method.need(file.resolve(strict=True) == file and 0 < file.stat().st_size <= 16384, "bounded_source_manifest")
    raw = file.read_bytes()
    method.need(sha256(raw).hexdigest() == expected_hash, "fixed_source_manifest_hash")
    result = {}
    for line in raw.decode("ascii").splitlines():
        digest, relative = line.split("  ", 1)
        method.need(re.fullmatch(r"[A-Za-z0-9_.-]+", relative) and relative not in result,
                    "distinct_verifiable_source_files")
        path = root / relative
        method.need(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= 1048576 and
                    sha256(path.read_bytes()).hexdigest() == digest, "all_source_files_hashes")
        result[relative] = digest
    method.need(expected_files is None or set(result) == expected_files, "exact_source_roster")
    return result


def stage_e599(path):
    members = manifest(path, "E599_STAGE.sha256", E599)
    names = ("owner_e599", "certificate_e599", "outward")
    method.need(not any(name in sys.modules for name in names), "fresh_verified_e599_dependencies")
    sys.path.insert(0, str(path))
    try:
        owner = import_module("owner_e599")
        method.need(all(Path(sys.modules[name].__file__).resolve() == path / (name + ".py") for name in names)
                    and set(members) == owner.STAGE and members["outward.py"] == owner.E584_OUTWARD,
                    "exact_loaded_e599_certifier")
    finally:
        sys.path.pop(0)
    return owner


def execute(a):
    started = perf_counter()
    src = manifest(ROOT, "E604_STAGE.sha256", a.stage_sha256, FILES)
    e599 = stage_e599(a.e599_source)
    cfg = a.e583_config
    info = cfg.stat()
    method.need(cfg.is_absolute() and cfg.resolve(strict=True) == cfg and cfg.is_file() and
                info.st_uid == os.getuid() and not info.st_mode & 0o077 and 0 < info.st_size <= 16384,
                "bounded_owner_only_configuration")
    hint = json.loads(cfg.read_bytes())
    owner, modules, parent_source = e599.parent_source(a.e583_source, hint)
    method.need(set(hint) == owner.CONFIG and hint["e581_aggregate_sha256"] == e599.E581_AGGREGATE and
                hint["rank_sha256"] == e599.E581_RANK, "exact_original_e581_scope")
    common, scorer, grader, scope = owner.predictive(hint["e581_stage"])
    config = common.record(cfg, None, private=True, cap=16384)
    method.need(config == hint, "stable_owner_only_configuration")
    parent = common.record(a.e583_aggregate, e599.E583_AGGREGATE)
    e599.verify_receipt(common, parent, parent_source, owner)
    with threadpool_limits(limits=2):
        threads = threadpool_info()
        method.need(threads and all(0 < x["num_threads"] <= 2 for x in threads), "two_cpu_blas_threads")
        twins, pins = e599.source_twins(owner, common, scorer, grader, scope, config, parent)
        _, panel, occurrences = owner.work.panels(twins, modules[0], modules[1])
        method.need(panel.dims == 384 and len(twins) == 401 and len(panel.source_queries) == 802 and
                    occurrences == parent["result"]["candidate_occurrences"] and
                    panel.m == parent["result"]["raw_constraints"], "exact_e583_source_geometry")
        comparison_count = 2 * sum(len(a) * len(b) for a, b in panel.exclusive)
        if comparison_count > e599.work.MAX_COMPARISONS:
            lower = {"status": "unresolved_comparison_cap", "comparison_occurrences": comparison_count}
            upper = {"status": "not_evaluated_due_comparison_cap"}
        else:
            lower = method.analyze(panel, e599.work)
            method.need(lower["comparison_occurrences"] == comparison_count, "all_original_raw_comparisons")
            previous = parent["result"]["proposals"]["raw_endpoint"]["full"]
            upper = (upper_e604.replay(panel, owner, modules, previous) if a.include_scaled_upper
                     else {"status": "not_requested"})
            if upper["status"] == "exact_verified_full_width_scaled_witnesses":
                for floor in method.FLOORS:
                    ls = Fraction(lower["floors"][str(floor)]["squared_norm_lower_exact"])
                    us = Fraction(upper["floors"][str(floor)]["squared_norm_upper_exact"])
                    method.need(ls <= us, "exact_lower_and_scaled_upper_bracket")
    elapsed = perf_counter() - started
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    method.need(elapsed < 720 and rss <= 4 * 1024**3, "whole_wall_and_rss_caps")
    result = {
        "study": STUDY, "stage_sha256": a.stage_sha256, "protocol_sha256": src["PROSPECTIVE_E604.md"],
        "role": common.HELD, "e599_stage_sha256": E599, "e583_stage_sha256": e599.E583,
        "e583_aggregate_sha256": e599.E583_AGGREGATE, "e581_stage_sha256": owner.E581,
        "e581_aggregate_sha256": e599.E581_AGGREGATE, "e581_rank_sha256": e599.E581_RANK,
        "original_source_feature_pins": pins, "pairs": 401, "endpoints": 802,
        "dual_parent_custody_before_supports": True, "original_publisher_test_opened": False,
        "rank_unconstrained_frobenius_capacity_only": True, "no_learning_prediction_or_completion_claim": True,
        "no_native_rows_scores_weights_or_features_emitted": True, "lower": lower, "scaled_upper": upper,
        "application_wall_seconds": elapsed, "peak_resident_bytes": rss,
        "cpu_threads_max": max(x["num_threads"] for x in threads),
    }
    return common.release(a.output, "minimum-norm.safe.json", result)


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("e599-source", "e583-source", "e583-config", "e583-aggregate", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage-sha256", required=True)
    p.add_argument("--include-scaled-upper", action="store_true")
    try:
        print(execute(p.parse_args()))
    except (AttributeError, ValueError, TypeError, KeyError, OverflowError, OSError, RuntimeError,
            ImportError, zipfile.BadZipFile):
        raise SystemExit("e604-exact-source-or-minimum-norm-admission-stop") from None


if __name__ == "__main__":
    main()
