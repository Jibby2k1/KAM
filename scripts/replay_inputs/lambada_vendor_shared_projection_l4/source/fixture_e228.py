"""Check device mismatches, frozen inherited calculation and E228 cost decisions."""
from argparse import ArgumentParser
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from statistics import median
import sys

from adapt_device import HERE, CHANGES, check, fp, load, replace_one, verify_source
from summarize_e228 import decision


def cause_bad(events,verify,key,value):
    bad=deepcopy(events)
    bad[0][key]=value
    try:
        verify(bad)
    except ValueError:
        return
    raise AssertionError("unchanged verifier accepted wrong live device identity")


def main(a):
    lock=load()
    source=HERE/"ancestor-e218"
    verify_source(source,lock)
    adjustment={name:fp(a.derivative/name) for name in CHANGES}
    for name,(old,new) in CHANGES.items():
        derived=(a.derivative/name).read_text()
        check(replace_one(derived,new,old)==(source/name).read_text(), "amendment touched original calculation")
    for name in ("fixture.hpp","host_fixture.cpp","HOST_FIXTURE_FNV64.txt"):
        check((a.derivative/name).read_bytes()==(source/name).read_bytes(),"original host contract differs")
    original_cwd=Path.cwd()
    import os
    os.chdir(a.derivative)
    sys.path.insert(0,str(a.derivative.resolve()))
    try:
        stage=import_module("fixture_receipt")
        verify=import_module("verify_receipt").verify
        events=stage.setup("exact")
        for name,value in (("device","NVIDIA RTX PRO 6000"),("compute_capability",[12,0]),
                           ("cuda_runtime",12090),("cublaslt_version",120805),("n",2048)):
            cause_bad(events,verify,name,value)
        got=verify(events)
        unqualified=verify(stage.setup("zero"))
    finally:
        os.chdir(original_cwd)
    rtx=json.loads((HERE/"e218-rtx-reference.json").read_bytes())
    yes=decision(got,lock,rtx)
    no=decision(unqualified,lock,rtx)
    check(yes["exact_replication"] and yes["width_only_practical_speed_gate"]
          and yes["independent_default_comparisons_available"] and not yes["shared_compact_below_default_practical_floor"]
          and not no["exact_replication"] and no["width_only_practical_speed_gate"] is None,"advertised L4 point decision differs")
    changes=deepcopy(got)
    pair=changes["matched_ratios"]
    width=[1.12]*8+[.99]*4
    pair["shared_compact_vs_shared_wide_prefix"]={"median_ratio":median(width),"after_faster_blocks":8,
                                                 "before_divided_by_after_each_block":width}
    below=decision(changes,lock,rtx)
    check(not below["width_only_practical_speed_gate"],"speed uses only median and forgot paired block count")
    gone={**got,"median_microseconds_per_gemm_by_route":{k:v for k,v in got["median_microseconds_per_gemm_by_route"].items()
                               if not k.startswith("default_")}}
    gone["matched_ratios"]={**got["matched_ratios"],"shared_compact_vs_default_compact":None,
                            "shared_compact_vs_default_wide_shifted":None}
    unanswered=decision(gone,lock,rtx)
    check(not unanswered["independent_default_comparisons_available"]
          and unanswered["shared_compact_below_default_practical_floor"] is None,"missing default must stay unreported")
    used=decision({"status":"technical_stop","diagnostic":"mock loader"},lock,rtx)
    check(used["exact_replication"] is None,"technical failure was called a proven zero shared outcome")
    result={"study":"E228","generated_host_and_summary_fixtures_only":True,"cuda_or_weights_loaded":False,
            "independent_capability_and_version_mismatch_rejections":5,"canonical_kernel_arithmetic_and_input_host_bytes_preserved":True,
            "derivative_sha256":adjustment,"practical_threshold_missing_default_and_technical_stop_checked":True,
            "ancestor_manifest_sha256":lock["ancestor_loader_manifest_sha256"],"source_protocol_sha256":fp(HERE/"PROTOCOL_E228.md")}
    with a.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2)
        f.write("\n")
    print("E228 generated staging fixture",fp(a.output))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--derivative",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.derivative=a.derivative.resolve()
    main(a)
