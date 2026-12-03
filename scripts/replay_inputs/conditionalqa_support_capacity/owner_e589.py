"""Owner-local E589 entry point. Source and aggregate commitments precede support access."""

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

import capacity_e589 as work


ROOT = Path(__file__).resolve().parent
STUDY = "kam-conditionalqa-support-delivery-capacity-e589-v1"
E583 = "8bef006653e2b97ad88b5dae8be935e039030be5a343265fefd87a52a277de09"
E583_AGGREGATE = "95492dbc8f790e29100b69580fad995abf53dee025bcb9ad20cf2355669c422e"
E581_AGGREGATE = "7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740"
E581_RANK = "39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53"
E514 = "a90efc75f06feb8724d91a5042ca65cf0dd77e2f27a0737ba474c94b54dc0547"
STAGE_FILES = {"PROSPECTIVE_E589.md", "README.md", "capacity_e589.py", "owner_e589.py",
               "fixture_e589.py", "GENERATED.safe.json"}


def source_manifest(folder, filename, pin, expected=None):
    work.need(folder.is_absolute() and folder.resolve(strict=True) == folder and folder.is_dir(),
              "canonical_ancestor_source_directory")
    manifest = folder / filename
    work.need(manifest.resolve(strict=True) == manifest and 0 < manifest.stat().st_size <= 16384,
              "bounded_ancestor_source_manifest")
    raw = manifest.read_bytes()
    work.need(sha256(raw).hexdigest() == pin, "ancestor_source_manifest_hash")
    records = {}
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ", 1)
        work.need(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in records, "exact_source_manifest_member")
        file = folder / name
        work.need(file.resolve(strict=True) == file and file.is_file() and 0 < file.stat().st_size <= 1048576
                  and sha256(file.read_bytes()).hexdigest() == digest, "source_manifest_validated_members")
        records[name] = digest
    work.need(expected is None or set(records) == expected, "exact_source_manifest_roster")
    return records


def load_sources(e583_source, e514_source, e501_source, e506_source, e510_source):
    e583_members = source_manifest(e583_source, "E583_STAGE.sha256", E583)
    e514_members = source_manifest(e514_source, "E514_STAGE.sha256", E514)
    work.need("capacity_e583" not in sys.modules and "owner_e583" not in sys.modules,
              "fresh_exact_ancestor_modules")
    sys.path.insert(0, str(e583_source))
    try:
        spec = util.spec_from_file_location("owner_e583", e583_source / "owner_e583.py")
        owner = util.module_from_spec(spec)
        sys.modules[spec.name] = owner
        spec.loader.exec_module(owner)
        work.need(Path(owner.work.__file__).resolve() == e583_source / "capacity_e583.py" and
                  set(e583_members) == owner.STAGE_FILES, "verified_e583_exact_module_and_source_paths")
    finally:
        sys.path.pop(0)
    modules = owner.libs(e501_source, e506_source, e510_source)
    core = owner.load_exact(e514_source, "capacity_e514.py", "capacity_e514", e514_members["capacity_e514.py"])
    work.need(core.old is modules[2] and core.old.exact is modules[0] and core.old.inherited is modules[1],
              "identical_pinned_exact_numeric_ancestors")
    return owner, core, e583_members


def previous_certificate(receipt, expected_fields):
    work.need(all(key in receipt and type(receipt[key]) is type(value) and receipt[key] == value
                  for key, value in expected_fields.items()), "exact_completed_e583_receipt")
    result = receipt["result"]
    work.need(result["pairs"] == 401 and result["endpoints"] == 802, "exact_previous_panel_size")
    proposal = result["proposals"]["raw_endpoint"]
    full, rank64 = proposal["full"], proposal["truncations"]["64"]
    for certificate, complete in ((full, 33), (rank64, 8)):
        work.need(certificate["status"] == "exact_full_roster_certificate" and
                  certificate["both_support_sets_fit_at_5"] == 241 and certificate["pairs"] == 401 and
                  certificate["endpoints"] == 802 and
                  certificate["positive_counts"] == {"direction": 401, "raw_strict": 401,
                    "both_complete_at_5": complete, "raw_strict_and_both_complete_at_5": complete},
                  "fixed_baseline_capacity_certificate_counts")
    return full


def execute(args):
    started = perf_counter()
    self_source = source_manifest(ROOT, "E589_STAGE.sha256", args.stage_sha256, STAGE_FILES)
    cfg = args.e583_config
    info = cfg.stat()
    work.need(cfg.is_absolute() and cfg.resolve(strict=True) == cfg and cfg.is_file() and
              info.st_uid == os.getuid() and not info.st_mode & 0o077 and 0 < info.st_size <= 16384,
              "bounded_owner_only_e583_config")
    hint = json.loads(cfg.read_bytes())
    owner, core, parent_source = load_sources(args.e583_source, args.e514_source, hint["e501_source"],
                                             hint["e506_source"], hint["e510_source"])
    work.need(set(hint) == owner.CONFIG and hint["e581_aggregate_sha256"] == E581_AGGREGATE and
              hint["rank_sha256"] == E581_RANK, "exact_registered_e581_grade_and_rank")
    common, scorer, grade, scope = owner.predictive(hint["e581_stage"])
    config = common.record(cfg, None, private=True, cap=16384)
    work.need(config == hint, "owner_config_stable_before_execution")
    parent = common.record(args.e583_aggregate, E583_AGGREGATE)
    historical = previous_certificate(parent, {
        "study": owner.STUDY, "stage_sha256": E583,
        "protocol_sha256": parent_source["PROSPECTIVE_E583.md"], "role": common.HELD,
        "e581_stage_sha256": owner.E581, "e581_aggregate_sha256": E581_AGGREGATE,
        "e580_rank_sha256": E581_RANK, "e501_stage_sha256": owner.E501, "e506_stage_sha256": owner.E506,
        "e510_stage_sha256": owner.E510, "all_target_labels_used_after_sealed_predictive_grade": True,
        "prior_predictive_gate_passed": False, "transductive_constructive_scope": True,
        "raw_or_capacity_prediction_claim": False, "no_official_test_opened": True, "owner_local_only": True,
        "no_rows_ranks_scores_weights_winners_or_coordinates_emitted": True,
    })
    # Thread scope includes E581 rank/feature authentication and all numerical/exact work.
    with threadpool_limits(limits=2):
        libraries = threadpool_info()
        work.need(libraries and all(0 < x["num_threads"] <= 2 for x in libraries), "maximum_two_cpu_threads")
        twins, _, baseline_gate, pins = owner.input_stage(common, scorer, grade, scope, config)
        work.need(not baseline_gate and pins == parent["e572_role_source_pins"], "exact_e583_source_feature_pins")
        result = work.run(twins, historical, owner.work, core)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = int(usage * (1 if sys.platform == "darwin" else 1024))
    elapsed = perf_counter() - started
    work.need(elapsed < 900 and rss <= 4 * 1024**3, "whole_wall_and_peak_resident_caps")
    receipt = {
        "study": STUDY, "role": common.HELD, "protocol_sha256": self_source["PROSPECTIVE_E589.md"],
        "stage_sha256": args.stage_sha256, "e583_stage_sha256": E583, "e583_aggregate_sha256": E583_AGGREGATE,
        "e581_stage_sha256": owner.E581, "e581_aggregate_sha256": E581_AGGREGATE, "e580_rank_sha256": E581_RANK,
        "e514_stage_sha256": E514, "e572_role_source_pins": pins,
        "e501_stage_sha256": owner.E501, "e506_stage_sha256": owner.E506, "e510_stage_sha256": owner.E510,
        "all_target_labels_used_after_sealed_predictive_grade": True, "transductive_constructive_scope": True,
        "raw_or_capacity_prediction_claim": False, "no_official_test_opened": True, "owner_local_only": True,
        "no_rows_ranks_scores_weights_winners_or_coordinates_emitted": True,
        "wall_sec": elapsed, "peak_resident_bytes": rss, "cpu_threads_max": max(x["num_threads"] for x in libraries),
        "result": result,
    }
    return common.release(args.output, "capacity.safe.json", receipt)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("e583-source", "e514-source", "e583-config", "e583-aggregate", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    try:
        print(execute(parser.parse_args()))
    except (ValueError, KeyError, OverflowError, TypeError, RuntimeError, OSError, ImportError, zipfile.BadZipFile):
        raise SystemExit("e589-exact-parent-source-or-capacity-admission-stop") from None


if __name__ == "__main__":
    main()
