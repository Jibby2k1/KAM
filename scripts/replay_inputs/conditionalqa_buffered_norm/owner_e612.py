"""Authenticated owner-local buffered exact ConditionalQA norm bracket."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
import json
import os
import stat
import sys
import zipfile

from threadpoolctl import threadpool_info, threadpool_limits

import search_e612 as work


ROOT = Path(__file__).resolve().parent
STUDY = "kam-e612-conditionalqa-buffered-full-constraint-norm-v1"
PROTOCOL = "1265bb271d71f99a4fc120ce9f3fc898806a1565ee36026408f7167e26ecdfc5"
E608_STAGE = "492fa41f5d1baed778a35f3a940c9e201d7f1cac7c49d93d39a741514cc0d76c"
E608_AGG = "f51049d56c2be4ec6dfaaca87fbdddd9404d3b26ee526b0b41c068ffad9bddc9"
E608_FILES = {"PROSPECTIVE_E608.md","README.md","search_e608.py","owner_e608.py",
              "fixture_e608.py","GENERATED.safe.json"}
FILES = {"PROSPECTIVE_E612.md","README.md","search_e612.py","owner_e612.py","guard_e612.py",
         "fixture_e612.py","GENERATED.safe.json","GENERATED_PROFILE.safe.json","SAFE_HISTORY_SCHEMA.safe.json"}
WALL_SECONDS = 900
RAW_SIGNED_ROWS = 6_436
EXPANDED_COMPARISONS = 13_140


def load_e608(source):
    manifest = source/"E608_STAGE.sha256"
    work.need(source.is_absolute() and source.resolve(strict=True)==source and source.is_dir()
              and manifest.resolve(strict=True)==manifest and 0<manifest.stat().st_size<=16_384,
              "bounded_e608_source_root")
    lock = manifest.read_bytes()
    work.need(sha256(lock).hexdigest()==E608_STAGE,"exact_e608_manifest")
    records = dict(line.split("  ",1)[::-1] for line in lock.decode("ascii").splitlines())
    work.need(set(records)==E608_FILES,"exact_e608_member_roster")
    for name,digest in records.items():
        child = source/name
        work.need(child.resolve(strict=True)==child and child.is_file() and 0<child.stat().st_size<=1_048_576
                  and sha256(child.read_bytes()).hexdigest()==digest,"exact_e608_source_file")
    names = ("owner_e608","search_e608")
    work.need(not any(name in sys.modules for name in names),"fresh_e608_import")
    sys.path.insert(0,str(source))
    try:
        mods = tuple(import_module(name) for name in names)
        work.need(all(Path(module.__file__).resolve()==source/(name+".py")
                      for name,module in zip(names,mods,strict=True)),"exact_e608_module_origin")
    finally:
        sys.path.pop(0)
    return mods


def admit_history(value, old604, parent, common, owner608, owner604, owner599, orig):
    common.check(value,{"study":owner608.STUDY,"stage_sha256":E608_STAGE,
                       "protocol_sha256":owner608.E608_PROTOCOL,"status":"fixed_floor_brackets_complete",
                       "role":common.HELD,"e604_stage_sha256":owner608.E604_SOURCE,
                       "e604_aggregate_sha256":owner608.E604_AGGREGATE,"e599_stage_sha256":owner604.E599,
                       "e583_stage_sha256":owner599.E583,"e583_aggregate_sha256":owner599.E583_AGGREGATE,
                       "e581_stage_sha256":orig.E581,"e581_aggregate_sha256":owner599.E581_AGGREGATE,
                       "pairs":401,"endpoints":802,"comparison_occurrences":EXPANDED_COMPARISONS,
                       "rank_unconstrained_frozen_e5_original_coordinates":True,
                       "transductive_capacity_not_predictive_evidence":True,
                       "no_original_publisher_test_opened":True,
                       "no_rows_features_scores_or_residuals_emitted":True},"same_original_e608_grade")
    work.need(value["original_feature_pins"]==old604["original_source_feature_pins"]
              ==parent["e572_role_source_pins"] and set(value["floors"])=={str(f) for f in work.FLOORS},
              "bound_historical_source_and_floors")
    work.need(parent["result"]["raw_constraints"]==RAW_SIGNED_ROWS
              and old604["lower"]["comparison_occurrences"]==EXPANDED_COMPARISONS,
              "separate_historical_signed_rows_and_expanded_comparisons")
    for floor in work.FLOORS:
        row = value["floors"][str(floor)]
        upper = row["new_upper"]
        lo,hi = (Fraction(row[k]) for k in ("best_squared_norm_lower_exact","best_squared_norm_upper_exact"))
        work.need(row["best_upper_is_new"] is True and upper["original_endpoints_verified"]==802
                  and Fraction(upper["squared_norm_upper_exact"])==hi and 0<lo<=hi
                  and Fraction(upper["minimum_raw_margin_certified_lower_exact"])>floor,
                  "strict_historical_original_bracket")


def signed_geometry(panel):
    # E583 counts signed key rows. E599 expands each endpoint's positive/negative Cartesian product.
    expanded = 0
    for lo,hi in zip(panel.starts[:-1],panel.starts[1:],strict=True):
        flags = panel.signs[lo:hi]
        positives,negatives = int((flags==1).sum()),int((flags==-1).sum())
        work.need(positives>0 and negatives>0 and positives+negatives==hi-lo,"complete_signed_endpoint")
        expanded += positives*negatives
    return panel.m,expanded


def secure_path(path, file_cap=None):
    meta = path.stat()
    work.need(path.is_absolute() and path.resolve(strict=True)==path and meta.st_uid==os.getuid()
              and not meta.st_mode&0o077,"owner_only_canonical_path")
    if file_cap is None:
        work.need(stat.S_ISDIR(meta.st_mode),"owner_output_parent_directory")
    else:
        work.need(stat.S_ISREG(meta.st_mode) and 0<meta.st_size<=file_cap,"bounded_owner_configuration")


def run(args):
    started = perf_counter()
    work.need(sys.platform=="darwin" or sys.platform.startswith("linux"),"supported_peak_rss_units")
    secure_path(args.output.parent)
    work.need(not args.output.exists() and not args.output.is_symlink(),"new_output_only")
    owner608,legacy = load_e608(args.e608_source)
    owner604,dual,_ = owner608.inherited(args.e604_source)
    source = owner604.manifest(ROOT,"E612_STAGE.sha256",args.stage_sha256,FILES)
    work.need(source["PROSPECTIVE_E612.md"]==PROTOCOL and Path(work.__file__).resolve()==ROOT/"search_e612.py",
              "fixed_e612_protocol_and_runtime")
    owner599 = owner604.stage_e599(args.e599_source)
    with threadpool_limits(limits=2):
        threads = threadpool_info()
        work.need(threads and all(0<x["num_threads"]<=2 for x in threads),"two_blas_threads")
        config = args.e583_config
        secure_path(config,16_384)
        with os.fdopen(os.open(config,os.O_RDONLY|os.O_NOFOLLOW),"rb") as stream:
            raw_config = stream.read(16_385)
        work.need(0<len(raw_config)<=16_384,"bounded_owner_configuration_read")
        cfg_hint = json.loads(raw_config)
        orig,modules,stamp = owner599.parent_source(args.e583_source,cfg_hint)
        work.need(set(cfg_hint)==orig.CONFIG and cfg_hint["e581_aggregate_sha256"]==owner599.E581_AGGREGATE
                  and cfg_hint["rank_sha256"]==owner599.E581_RANK,"fixed_original_grade_and_rank")
        common,scorer,grader,scope = orig.predictive(cfg_hint["e581_stage"])
        cfg = common.record(config,sha256(raw_config).hexdigest(),private=True,cap=16_384)
        old583 = common.record(args.e583_aggregate,owner599.E583_AGGREGATE)
        owner599.verify_receipt(common,old583,stamp,orig)
        old604 = owner608.historical_record(args.e604_aggregate,common,owner604,owner599)
        old608 = common.record(args.e608_aggregate,E608_AGG)
        admit_history(old608,old604,old583,common,owner608,owner604,owner599,orig)
        # The inherited join authenticates the blinded original feature envelope before owner support access.
        twins,pins = owner599.source_twins(orig,common,scorer,grader,scope,cfg,old583)
        work.check_rss()
        _,panel,count = orig.work.panels(twins,modules[0],modules[1])
        work.check_rss()
        work.need(len(twins)==401 and panel.source_queries.shape==(802,384)
                  and pins==old608["original_feature_pins"] and count==old583["result"]["candidate_occurrences"],
                  "frozen_original_panel_dimensions")
        signed_rows,comparisons = signed_geometry(panel)
        work.need(signed_rows==RAW_SIGNED_ROWS and comparisons==EXPANDED_COMPARISONS,
                  "distinct_native_signed_row_and_comparison_counts")
        result = work.certify(panel,modules,owner599.work,legacy,old608["floors"],dual)
        work.need(result["comparison_occurrences"]==comparisons,"independent_expansion_count_parity")
    elapsed,rss = perf_counter()-started,work.peak_rss()
    work.need(elapsed<WALL_SECONDS and rss<=work.RSS_BYTES,"whole_run_wall_and_peak_rss")
    return common.release(args.output,"verified-buffered-brackets.safe.json",{
        "study":STUDY,"status":"buffered_brackets_complete","protocol_sha256":PROTOCOL,
        "stage_sha256":args.stage_sha256,"e608_stage_sha256":E608_STAGE,"e608_aggregate_sha256":E608_AGG,
        "e604_stage_sha256":owner608.E604_SOURCE,"e604_aggregate_sha256":owner608.E604_AGGREGATE,
        "e599_stage_sha256":owner604.E599,"e583_stage_sha256":owner599.E583,
        "e583_aggregate_sha256":owner599.E583_AGGREGATE,"e581_aggregate_sha256":owner599.E581_AGGREGATE,
        "e581_rank_sha256":owner599.E581_RANK,"original_feature_pins":pins,"role":common.HELD,
        "pairs":401,"endpoints":802,"dimensions":384,"candidate_occurrences":count,
        "original_signed_key_row_occurrences":signed_rows,
        "all_receipts_authenticated_before_supports":True,"no_original_publisher_test_opened":True,
        "no_rows_ranks_coordinates_or_matrices_emitted":True,"unrestricted_fixed_scope_only":True,
        "cpu_threads_max":max(x["num_threads"] for x in threads),"wall_seconds":elapsed,"peak_rss_bytes":rss,
        **result})


def main():
    p = ArgumentParser(description=__doc__)
    for path in ("e608-source","e608-aggregate","e604-source","e604-aggregate","e599-source",
                 "e583-source","e583-config","e583-aggregate","output"):
        p.add_argument("--"+path,type=Path,required=True)
    p.add_argument("--stage-sha256",required=True)
    try:
        print(run(p.parse_args()))
    except (ValueError,TypeError,KeyError,OverflowError,AttributeError,OSError,RuntimeError,
            zipfile.BadZipFile,ImportError):
        raise SystemExit("e612-exact-source-or-certificate-stop") from None


if __name__=="__main__":
    main()
