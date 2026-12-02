"""Read sealed E192 count receipts and summarize, without projections or model assets."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from common import HERE, checked, digest, key, require, write
from compact import RESTRICTED
from diagnose import ASSIGNMENTS, DEVICE_LIMIT
from projection import LAYOUTS, OPS, PAIRS
from run_projection import SEEDS, STUDY


LANES=("stock_bf16","fp32_before_round","fp32_rounded_to_bf16")


def combine(items):
    counts=["coordinates","changed_raw_bits","changed_numeric_coordinates","changed_raw_rows","changed_numeric_rows"]
    return {"cases":len(items),"raw_exact_cases":sum(x["changed_raw_bits"]==0 for x in items),
            "numerically_exact_cases":sum(x["changed_numeric_coordinates"]==0 for x in items),
            **{k:sum(x[k] for x in items) for k in counts},
            "maximum_absolute_difference":max(x["max_abs"] for x in items),
            "mean_absolute_difference_across_coordinates":
                sum(x["mean_abs"]*x["coordinates"] for x in items)/sum(x["coordinates"] for x in items)}


def verify_pair(v,dtype):
    require(v["dtype"]==dtype and v["coordinates"]==v["features"]*v["compared_rows"]
            and 0<=v["changed_numeric_coordinates"]<=v["changed_raw_bits"]<=v["coordinates"]
            and 0<=v["changed_numeric_rows"]<=v["changed_raw_rows"]<=v["compared_rows"]
            and isfinite(v["max_abs"]) and 0<=v["mean_abs"]<=v["max_abs"],
            "Incomplete or invalid aggregate coordinates")


def summarize(run,pin):
    terminal=checked(run/"terminal.json",pin)
    require(terminal["status"]=="generated-only-complete" and terminal["study"]==STUDY and
            terminal["native_input_interface"] is False and terminal["held_wire_opened"] is False
            and terminal["projection_precision"]["allow_tf32"] is False
            and terminal["projection_precision"]["fp32_matmul_precision"]=="highest"
            and terminal["source_seeds"]==list(SEEDS) and terminal["registered_views"]==list(RESTRICTED)
            and terminal["protocol_sha256"]==digest(HERE/"PROJECTION_PROTOCOL.md")
            and terminal["cpu_fixture_sha256"]==digest(HERE/"projection-cpu-fixture.json"),"E192 source or terminal status invalid")
    tags={key(a):list(a) for a in ASSIGNMENTS}
    require(set(terminal["artifact_sha256s"])==set(tags),"E192 assignments incomplete")
    for tag,assignment in tags.items():
        package=checked(run/f"isolated-{tag}.json",terminal["artifact_sha256s"][tag])
        require(package["assignment"]==assignment and max(package["device_peak"].values())<=DEVICE_LIMIT
                and set(package["by_generated_seed"])=={str(s) for s in SEEDS},"Checkpoint or resource scope changed")
        by_mode=package["by_generated_seed"]
        require(all(set(x)==set(RESTRICTED) for x in by_mode.values()),"E192 shape comparison missing")
        tags[tag]=by_mode
    ordered=[(k,s,m,v) for k,seeds in tags.items() for s,views in seeds.items() for m,v in views.items()]
    require(len(ordered)==27,"Expected three checkpoints times three seeds times three fixed views")
    by_proj={p:{l:{pair:[] for pair in PAIRS} for l in LANES} for p in OPS}
    preserved={p:{l:{name:0 for name in LAYOUTS} for l in ("stock","fp32")} for p in OPS}
    hooks=[]
    timing={}
    k_restored={pair:{"stock_breaks_raw_exact":0,"fp32_rounded_restores_on_stock_fail":0} for pair in PAIRS}
    for tag,seed,mode,v in ordered:
        require(v["exact_visible_input_across_common_input_controls"] and
                set(v["projection"])==set(OPS) and set(v["layout_shape_and_stride"])==set(LAYOUTS),
                "Compared different aligned common input")
        for layout,z in v["layout_shape_and_stride"].items():
            expected=40 if layout.startswith("compact40") else 64
            require(z["shape"][:2]==[4,expected] and z["visible_rows"]+z["dead_rows"]==4*expected,
                    "Physical carrier not registered")
        if seed==str(SEEDS[0]):
            require(set(v["same_original_model_hook_call_parity"])=={"native64","compact40_actual"},
                    "Actual original first forward checks missing")
            hooks.extend(v["same_original_model_hook_call_parity"].values())
        if tag==key(ASSIGNMENTS[0]) and seed==str(SEEDS[0]):
            timing[mode]={"pack_only":v["cuda_timing_pack_only"],
                          "projection_only":{p:v["projection"][p]["cuda_timing_projection_only"] for p in OPS}}
        else:
            require(v["cuda_timing_pack_only"] is None,"Unexpected timing schedule")
        for p,o in v["projection"].items():
            repeat_names=("stock_same_shape_repeats_exact","fp32_same_shape_repeats_exact")
            for precision,name in zip(("stock","fp32"),repeat_names,strict=True):
                require(set(o[name])==set(LAYOUTS),"Same-shape control missing")
                for layout,valid in o[name].items():
                    preserved[p][precision][layout]+=int(valid)
            for lane in LANES:
                require(set(o[lane])==set(PAIRS),"Required direct controls missing")
                for pair,value in o[lane].items():
                    verify_pair(value,"torch.float32" if lane=="fp32_before_round" else "torch.bfloat16")
                    by_proj[p][lane][pair].append(value)
        for pair,y in k_restored.items():
            op=v["projection"]["k_proj"]
            if op["stock_bf16"][pair]["changed_raw_bits"]:
                y["stock_breaks_raw_exact"]+=1
                y["fp32_rounded_restores_on_stock_fail"]+=int(op["fp32_rounded_to_bf16"][pair]["changed_raw_bits"]==0)
    return {"study":STUDY,"verified_terminal_sha256":pin,"logical_cases":len(ordered),"runtime":terminal["runtime"],
            "norm_matched_across_native_and_compact_cases":sum(v["exact_visible_input_across_every_layout"] for _,_,_,v in ordered),
            "actual_first_forward_hook_raw_exact_counts":{name:sum(x[name] for x in hooks) for name in hooks[0]},
            "actual_first_forward_hook_pairs":len(hooks),
            "matched_counts_by_projection":{p:{l:{pair:combine(rows) for pair,rows in pairs.items()}
                                                for l,pairs in lanes.items()} for p,lanes in by_proj.items()},
            "exact_same_shape_repeat_cases_by_layout":preserved,"k_fp32_restoration":k_restored,
            "untouched_original_seed_cuda_event_us":timing,"held_wire_opened":False,"end_to_end_timing_claim":False}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--terminal-sha",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    print(write(args.output,summarize(args.run,args.terminal_sha),sync=True))
