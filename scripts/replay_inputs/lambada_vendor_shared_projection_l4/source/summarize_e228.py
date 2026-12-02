"""Report the frozen L4 width and default-cost decisions from inherited readback."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median
import json

from adapt_device import HERE, check, fp, load


def measured_ratio(row):
    if row is None:
        return None
    values=row["before_divided_by_after_each_block"]
    check(len(values)==12 and all(isfinite(v) and v>0 for v in values)
          and row["median_ratio"]==median(values)
          and row["after_faster_blocks"]==sum(v>1 for v in values),"inherited matched event timing does not reconcile")
    return row


def decision(raw,lock,rtx):
    if raw["status"]=="technical_stop":
        return {"study":"E228","status":"technical_stop","exact_replication":None,
                "width_only_practical_speed_gate":None,"independent_default_comparisons_available":False,
                "notes":"A technical stop does not evaluate exact descriptor existence.",
                "technical_diagnostic":raw.get("diagnostic")}
    h=raw["frozen_runtime_and_geometry"]
    check(raw["study"]=="E218" and raw["role"]=="primary" and raw["synthetic_only"] is True
          and raw["kernel_identity_established"] is False and h["device"]==lock["expected_device_name"]
          and h["compute_capability"]==lock["expected_compute_capability"]
          and h["n"]==lock["n"] and h["cuda_runtime"]==lock["expected_runtime"]
          and h["cublaslt_version"]==lock["expected_cublaslt"],"wrong deployment or inherited numerical scope")
    exact=raw["candidate_counts"]["strict_exact"]>0
    check(exact==(raw["status"]=="shared_exact"),"inherited exact descriptor conclusion differs")
    d=raw["matched_ratios"]
    width=measured_ratio(d["shared_compact_vs_shared_wide_prefix"])
    shared_default=measured_ratio(d["shared_compact_vs_default_compact"])
    default_native=measured_ratio(d["shared_compact_vs_default_wide_shifted"])
    check(exact==(width is not None),"exact route did not time the original same-descriptor width control")
    available=set(raw["median_microseconds_per_gemm_by_route"])
    independent="default_compact" in available and "default_wide_shifted" in available
    speed=None if width is None else (width["median_ratio"]>=lock["width_only_median_ratio_minimum"]
        and width["after_faster_blocks"]>=lock["width_only_fast_blocks_minimum"])
    penalty=None if shared_default is None else shared_default["median_ratio"]<lock[
        "practical_floor_shared_compact_relative_to_independent_default"]
    check((shared_default is not None)==(default_native is not None)==(exact and independent),
          "default comparison claims a missing matched control")
    check(rtx["role"]=="primary" and rtx["status"]=="shared_exact" and
          rtx["frozen_runtime_and_geometry"]["compute_capability"]==[12,0],"wrong pinned RTX comparator")
    return {"study":"E228","status":raw["status"],"exact_replication":exact,
            "width_only_practical_speed_gate":speed,"independent_default_comparisons_available":independent,
            "shared_compact_below_default_practical_floor":penalty,
            "frozen_thresholds":{"width_only_paired_median_minimum":lock["width_only_median_ratio_minimum"],
              "width_only_faster_blocks_minimum":lock["width_only_fast_blocks_minimum"],
              "paired_shared_compact_ratio_to_default_floor":lock["practical_floor_shared_compact_relative_to_independent_default"]},
            "l4_checked_receipt":raw,
            "rtx_reference":{"candidate_counts":rtx["candidate_counts"],
                 "width_only_ratio":rtx["matched_ratios"]["shared_compact_vs_shared_wide_prefix"],
                 "independent_default_pair_timed":"default_compact" in rtx["median_microseconds_per_gemm_by_route"],
                 "driver":rtx["frozen_runtime_and_geometry"]["cuda_driver"],
                 "device_local_selected_config":rtx["selected"]["config"]},
            "independent_per_device_config_search":True,"identical_cross_device_output_tested":False,
            "kernel_identity_or_serving_claim":False}


def main(a):
    lock=load()
    rtx=json.loads((HERE/"e218-rtx-reference.json").read_bytes())
    raw=json.loads(a.inherited_summary.read_bytes())
    report=decision(raw,lock,rtx)
    result={**report,"ancestor_rtx_summary_sha256":lock["ancestor_rtx_summary_sha256"],
            "inherited_l4_verifier_summary_sha256":fp(a.inherited_summary),
            "e228_protocol_sha256":fp(HERE/"PROTOCOL_E228.md"),
            "l4_lock_sha256":fp(HERE/"COUNTERFACTUAL_LOCK_E228.json")}
    with a.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("E228",report["status"],fp(a.output))
    return 3 if report["status"]=="technical_stop" else 0


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--inherited-summary",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    raise SystemExit(main(p.parse_args()))
