"""Owner-local E608 with an exact archived-bound chain and aggregate-only exit."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
import json
import os
import resource
import stat
import sys
import zipfile

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import search_e608 as m


ROOT = Path(__file__).resolve().parent
STUDY = "kam-e608-conditionalqa-restricted-dual-norm-v1"
E604_SOURCE = "9c6e2fab21032ee917b00b550a0d67e7bfc35232794c8c87dae9353b53cc3bf4"
E604_AGGREGATE = "5b7196f681b8fabfa05b5c4bfde5b584747276178bcb117e22c34275a696a8db"
E604_PROTOCOL = "b7d1b8a03bf588fc8d4e1b5001527c9ba0580e2a8f3a608410d41673e54e38fc"
E604_FILES = {"PROSPECTIVE_E604.md", "README.md", "dual_e604.py", "owner_e604.py", "upper_e604.py",
              "fixture_e604.py", "GENERATED.safe.json"}
FILES = {"README.md", "PROSPECTIVE_E608.md", "search_e608.py", "owner_e608.py", "fixture_e608.py",
         "GENERATED.safe.json"}
E608_PROTOCOL = "3a080292c7db2b9611041886c3f380cd76cf108953d464897f45bb23993e97ff"


def inherited(directory):
    manifest = directory/"E604_STAGE.sha256"
    m.need(directory.is_absolute() and directory.resolve(strict=True)==directory
           and manifest.resolve(strict=True)==manifest and 0<manifest.stat().st_size<=16_384,
           "canonical_e604_source")
    m.need(sha256(manifest.read_bytes()).hexdigest()==E604_SOURCE, "exact_original_e604_manifest")
    names = ("owner_e604", "dual_e604", "upper_e604")
    m.need(not any(name in sys.modules for name in names), "fresh_exact_e604_import")
    # Authenticate before importing source, even the original manifest helper.
    records = dict(line.split("  ",1)[::-1] for line in manifest.read_text().splitlines())
    m.need(set(records)==E604_FILES, "exact_original_e604_source_files")
    for file,digest in records.items():
        source = directory/file
        m.need(source.resolve(strict=True)==source and source.is_file() and 0<source.stat().st_size<=1_048_576
               and sha256(source.read_bytes()).hexdigest()==digest, "exact_original_e604_file")
    sys.path.insert(0,str(directory))
    try:
        modules = tuple(import_module(name) for name in names)
        m.need(all(Path(module.__file__).resolve()==directory/(name+".py")
                   for name,module in zip(names,modules,strict=True)), "exact_e604_module_origin")
    finally:
        sys.path.pop(0)
    return modules


def historical_record(path, common, owner604, owner599):
    x = common.record(path,E604_AGGREGATE)
    common.check(x,{"study":owner604.STUDY,"stage_sha256":E604_SOURCE,
                    "protocol_sha256":E604_PROTOCOL,"role":common.HELD,
                    "e599_stage_sha256":owner604.E599,"e583_stage_sha256":owner599.E583,
                    "e583_aggregate_sha256":owner599.E583_AGGREGATE,"e581_aggregate_sha256":owner599.E581_AGGREGATE,
                    "e581_rank_sha256":owner599.E581_RANK,"pairs":401,"endpoints":802,
                    "dual_parent_custody_before_supports":True,"original_publisher_test_opened":False,
                    "rank_unconstrained_frobenius_capacity_only":True,
                    "no_native_rows_scores_weights_or_features_emitted":True}, "exact_historical_e604_receipt")
    anchors = x["scaled_upper"]
    common.check(anchors,{"status":"exact_verified_full_width_scaled_witnesses",
                         "historical_all_certificate_fields_replayed":True,"original_endpoints_verified":802},
                "complete_historical_e604_primal_certificate")
    m.need(common.is_pin(anchors["new_raw_residual_wire_sha256"])
           and Fraction(anchors["exact_raw_minimum_gap"])>0
           and type(x["lower"]["comparison_occurrences"]) is int
           and 0<x["lower"]["comparison_occurrences"]<=605_000, "bounded_original_complete_bracket")
    for floor in m.FLOORS:
        key=str(floor)
        upper=anchors["floors"][key]
        lo=Fraction(x["lower"]["floors"][key]["squared_norm_lower_exact"])
        hi=Fraction(upper["squared_norm_upper_exact"])
        m.need(0<lo<=hi and Fraction(upper["minimum_scaled_raw_margin_exact"])>floor,
               "complete_historical_nonzero_lower_and_strict_upper")
    return x


def inherit_anchor(panel, owner583, modules, upper604, saved, old_anchor):
    exact, raw, dense = modules
    try:
        candidate, _ = owner583.work.proposal(panel,dense,exact,perf_counter()+owner583.work.SOLVE_SEC)
        if candidate is None:
            return None,None,"no_frozen_parent_proposal"
        wire = exact.residual_wire(candidate)
        m.need(wire[2]==old_anchor["new_raw_residual_wire_sha256"], "historical_e604_anchor_wire_digest")
        stop = perf_counter()+owner583.work.EXACT_SEC
        reproduced = owner583.work.exact_candidate(panel,wire,exact,raw,stop)
        m.need(saved=={"status":"exact_full_roster_certificate",**reproduced},
               "complete_historical_raw_certificate_regeneration")
        margins = upper604.raw_margins(panel,wire,exact,stop)
        m.need(min(margins)>0 and min(margins)==Fraction(saved["exact_raw_minimum_gap"])
               ==Fraction(old_anchor["exact_raw_minimum_gap"]), "independent_positive_anchor_check")
    except exact.Budget:
        return None,None,"bounded_original_anchor_clock"
    except ValueError as error:
        if str(error) in {"e608-historical_e604_anchor_wire_digest",
                          "e608-complete_historical_raw_certificate_regeneration",
                          "e608-independent_positive_anchor_check",
                          "e501-bounded-fp64-to-exact-int64-quantization"}:
            return None,None,"original_anchor_exact_replay_unavailable"
        raise
    return wire,margins,"exact_original_anchor_replayed"


def certify(panel, owner583, modules, ancestor, old, saved, dual604, upper604):
    study = ancestor.Study(panel)
    m.need(study.m==old["lower"]["comparison_occurrences"], "complete_historical_exclusive_comparison_count")
    op = m.SignedOperator(study)
    searches = {}
    dual_candidates = []
    primal_candidates = {}
    for floor in m.FLOORS:
        w,lam,logs = m.search(op,floor,perf_counter()+m.SEARCH_SECONDS)
        primal_candidates[floor] = w
        dual_candidates.append((floor,ancestor.quantized(lam)))
        searches[str(floor)] = logs
    duals = {}
    bound = dict.fromkeys(m.FLOORS,Fraction(0))
    stop = perf_counter()+m.DUAL_SECONDS
    for source,trial in dual_candidates:
        if trial is None:
            duals[str(source)] = {"status":"unavailable"}
            continue
        try:
            ancestor.live(stop)
            enclosed = study.exact_c(trial,stop)
            trace_upper = float(ancestor.o.sum_out(np.diag(enclosed[1]),0,True))
            energy_upper = ancestor.norm_square_upper(enclosed)
            ancestor.live(stop)
            m.need(np.isfinite(trace_upper) and np.isfinite(energy_upper), "finite_verified_dual_enclosure")
        except ancestor.Budget:
            duals[str(source)] = {"status":"bounded_exact_clock"}
            continue
        per_floor = {f:m.floor_bound((trace_upper,energy_upper),f,dual604) for f in m.FLOORS}
        bound = {f:max(bound[f],per_floor[f]) for f in m.FLOORS}
        duals[str(source)] = {"status":"exact_enclosed_integer_direction",
                              "nonzero_multipliers_after_rounding":int(np.count_nonzero(trial)),
                              "base_trace_upper_hex":trace_upper.hex(),"frob_energy_upper_hex":energy_upper.hex(),
                              "floor_squared_norm_lower_exact":{str(k):str(v) for k,v in per_floor.items()}}
    exact = modules[0]
    primal = {}
    statuses = {}
    missing = {}
    stop = perf_counter()+m.PRIMAL_SECONDS
    for floor,w in primal_candidates.items():
        try:
            exact.live(stop)
            wire = exact.residual_wire(w)
            margins = upper604.raw_margins(panel,wire,exact,stop)
            exact.live(stop)
        except exact.Budget:
            statuses[str(floor)] = {"status":"bounded_initial_primal_exact_clock"}
            continue
        except ValueError as error:
            if str(error)!="e501-bounded-fp64-to-exact-int64-quantization":
                raise
            statuses[str(floor)] = {"status":"proposal_outside_dyadic_quantization_range"}
            continue
        small = min(margins)
        row = {"status":"exact_direct_quantized" if small>floor else "exact_rounded_candidate_short",
               "candidate_minimum_raw_margin_exact":str(small),
               "endpoints_below_or_tied_requested_floor":sum(x<=floor for x in margins),
               "candidate_squared_norm_exact":str(m.squared_energy(wire))}
        statuses[str(floor)] = row
        if small>floor:
            primal[floor] = {"method":"direct_dyadic_verified","original_endpoints_verified":len(margins),
                             "minimum_raw_margin_certified_lower_exact":str(small),
                             "squared_norm_upper_exact":row["candidate_squared_norm_exact"]}
        else:
            missing[floor] = (wire,margins)
    anchor_status = "not_needed_for_completed_primal_candidates"
    if missing:
        anchor,margins,anchor_status = inherit_anchor(panel,owner583,modules,upper604,saved,old["scaled_upper"])
        if anchor is not None:
            stop = perf_counter()+m.PRIMAL_SECONDS
            for floor,(wire,original) in missing.items():
                for buffer in (m.SLACK,Fraction(1,4)):
                    try:
                        proposal=m.mixed_upper(wire,original,anchor,margins,floor,buffer,stop)
                    except m.Budget:
                        statuses[str(floor)]["mixing_clock_stopped"] = True
                        break
                    if (floor not in primal or Fraction(proposal["squared_norm_upper_exact"])
                            < Fraction(primal[floor]["squared_norm_upper_exact"])):
                        primal[floor] = proposal
    return {"comparison_occurrences":study.m,"search":searches,"new_dual_witnesses":duals,
            "rounded_primal_dispositions":statuses,"historical_anchor_for_repair":anchor_status,
            "floors":{str(f):m.report_bracket(bound[f],primal.get(f),
                     Fraction(old["lower"]["floors"][str(f)]["squared_norm_lower_exact"]),
                     Fraction(old["scaled_upper"]["floors"][str(f)]["squared_norm_upper_exact"]),dual604)
                      for f in m.FLOORS}}


def run(args):
    start = perf_counter()
    owner604,dual604,upper604 = inherited(args.e604_source)
    source = owner604.manifest(ROOT,"E608_STAGE.sha256",args.stage_sha256,FILES)
    m.need(source["PROSPECTIVE_E608.md"]==E608_PROTOCOL,"exact_e608_prospective")
    e599 = owner604.stage_e599(args.e599_source)
    config = args.e583_config
    st = config.stat()
    m.need(config.is_absolute() and config.resolve(strict=True)==config and stat.S_ISREG(st.st_mode)
           and st.st_uid==os.getuid() and not st.st_mode&0o077 and 0<st.st_size<=16_384,
           "owner_configuration_private")
    hint = json.loads(config.read_bytes())
    orig,modules,parent_stamp=e599.parent_source(args.e583_source,hint)
    m.need(set(hint)==orig.CONFIG and hint["e581_aggregate_sha256"]==e599.E581_AGGREGATE
           and hint["rank_sha256"]==e599.E581_RANK, "fixed_original_grade_and_rank")
    c,scorer,grader,scope = orig.predictive(hint["e581_stage"])
    cfg = c.record(config,None,private=True,cap=16_384)
    m.need(cfg==hint,"stable_owner_configuration")
    previous=c.record(args.e583_aggregate,e599.E583_AGGREGATE)
    e599.verify_receipt(c,previous,parent_stamp,orig)
    old=historical_record(args.e604_aggregate,c,owner604,e599)
    with threadpool_limits(limits=2):
        threads=threadpool_info()
        m.need(bool(threads) and all(0<x["num_threads"]<=2 for x in threads),"two_blas_threads")
        # Inherited admission authenticates completed predictive/capacity and all
        # source/rank encodings before reading the input owner's support ordinals.
        twins,pins=e599.source_twins(orig,c,scorer,grader,scope,cfg,previous)
        m.need(pins==old["original_source_feature_pins"],"same_original_e604_feature_binding")
        _,panel,occurrences=orig.work.panels(twins,modules[0],modules[1])
        m.need(panel.dims==384 and len(twins)==401 and len(panel.source_queries)==802
               and panel.m==previous["result"]["raw_constraints"]
               and occurrences==previous["result"]["candidate_occurrences"],
               "original_e583_raw_dimensions")
        saved=previous["result"]["proposals"]["raw_endpoint"]["full"]
        results=certify(panel,orig,modules,e599.work,old,saved,dual604,upper604)
    elapsed=perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    m.need(elapsed<900 and rss<=4*1024**3,"wall_and_rss_limits")
    record={"study":STUDY,"status":"fixed_floor_brackets_complete","stage_sha256":args.stage_sha256,
            "protocol_sha256":E608_PROTOCOL,"role":c.HELD,"e604_stage_sha256":E604_SOURCE,
            "e604_aggregate_sha256":E604_AGGREGATE,"e599_stage_sha256":owner604.E599,
            "e583_stage_sha256":e599.E583,"e583_aggregate_sha256":e599.E583_AGGREGATE,
            "e581_stage_sha256":orig.E581,"e581_aggregate_sha256":e599.E581_AGGREGATE,
            "rank_unconstrained_frozen_e5_original_coordinates":True,
            "transductive_capacity_not_predictive_evidence":True,"no_original_publisher_test_opened":True,
            "no_rows_features_scores_or_residuals_emitted":True,"pairs":401,"endpoints":802,
            "original_feature_pins":pins,"wall_seconds":elapsed,"peak_rss_bytes":rss,
            "cpu_threads_max":max(x["num_threads"] for x in threads),**results}
    return c.release(args.output,"verified-brackets.safe.json",record)


def main():
    p=ArgumentParser(description=__doc__)
    for q in ("e604-source","e604-aggregate","e599-source","e583-source","e583-config","e583-aggregate","output"):
        p.add_argument("--"+q,type=Path,required=True)
    p.add_argument("--stage-sha256",required=True)
    try:
        print(run(p.parse_args()))
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError, OSError, RuntimeError,
            zipfile.BadZipFile, ImportError):
        raise SystemExit("e608-exact-source-or-certificate-stop") from None


if __name__=="__main__":
    main()
