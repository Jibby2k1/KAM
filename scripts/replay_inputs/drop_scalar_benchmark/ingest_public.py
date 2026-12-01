"""Create a count-only E144 terminal receipt after authorized private local grading."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose,isfinite
from pathlib import Path
import statistics

BASE=Path(__file__).resolve().parent


def get(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require_keys(obj,names):
    assert set(obj)==set(names),(set(obj),set(names))


def approx(a,b):
    assert isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)


def safe_count(value,max_value):
    assert type(value) is int and 0<=value<=max_value


def nonnegative(value):
    assert type(value) in (float,int) and isfinite(value) and value>=0


def interval_pair(value,low,high):
    assert len(value)==2 and all(isfinite(x) and low<=x<=high for x in value)


def validate_slots(path,job):
    data=[r.split("|") for r in path.read_text().splitlines() if r]
    exact=[s for s in data if s[0]==job]
    assert len(exact)==1
    ident,state,exit_code,elapsed,wall_limit,allocated,account,partition=exact[0][:8]
    assert account=="joel.harley" and partition=="hpg-rtx6000" and int(wall_limit)==60
    t={k:int(v) for k,v in (entry.split("=") for entry in allocated.split(",")) if k.startswith("gres/gpu")}
    assert t and set(t.values())=={1}
    assert 0<=int(elapsed)<=3600 and ident==job
    assert state.split()[0] in ("COMPLETED","FAILED","TIMEOUT","CANCELLED")
    return {"job_id":ident,"state":state.split()[0],"exit_code":exit_code,"elapsed_seconds":int(elapsed),
            "wall_minutes":int(wall_limit),"gpu_count":1,"partition":partition,"account":account,
            "scheduler_input_sha256":digest(path)}


def validate_timing(t,spec,source,identifiers):
    require_keys(t,("checkpoints","benchmark_batches","used_timing_prompt_roster_only","forced_widths",
         "preflight_elapsed_s","timing_loop_s","projected_main_s","projected_all_in_s","go",
         "limit_projection_s","allocation_ceiling_s","benchmark_prompts_deserialized_before_timing_pass"))
    c=spec["timing"]
    assert t["used_timing_prompt_roster_only"] is True and t["benchmark_prompts_deserialized_before_timing_pass"] is False
    largest=source["panels"]["benchmark"]["max_width"]
    assert t["forced_widths"]==[max(32,largest//2),largest]
    b=source["panels"]["benchmark"]["size"]//spec["batch"]
    assert t["benchmark_batches"]==224==len(identifiers)*b
    assert set(t["checkpoints"])==set(identifiers)
    projected=0
    peaks=[]
    for row in t["checkpoints"].values():
        require_keys(row,("model_load_s","model_unload_s","peak_allocated_mib",
                         "independent_timing_batch_s","forced_32_full_batch_s","inherited_cache_fixture"))
        names=row["forced_32_full_batch_s"]
        assert set(names)=={str(w) for w in t["forced_widths"]}
        assert all(len(z)==c["repeats_per_shape"] for z in names.values())
        assert len(row["independent_timing_batch_s"])==3
        for v in (row["model_load_s"],row["model_unload_s"],row["peak_allocated_mib"],
                  *row["independent_timing_batch_s"],*(v for values in names.values() for v in values)):
            nonnegative(v)
        cache=row["inherited_cache_fixture"]
        require_keys(cache,("mean_abs","max_abs","same_argmax","cases"))
        nonnegative(cache["mean_abs"])
        nonnegative(cache["max_abs"])
        assert cache["cases"]==2 and 0<=cache["same_argmax"]<=2 and cache["mean_abs"]<.2
        projected+=c["slack_factor"]*(b*max(max(values) for values in names.values())+
                                      row["model_load_s"]+row["model_unload_s"])
        peaks.append(row["peak_allocated_mib"])
    for name in ("preflight_elapsed_s","timing_loop_s","projected_main_s","projected_all_in_s"):
        nonnegative(t[name])
    approx(t["projected_main_s"],projected)
    approx(t["projected_all_in_s"],t["preflight_elapsed_s"]+projected+c["minimum_decommission_s"])
    assert t["timing_loop_s"]<=t["preflight_elapsed_s"]+0.1
    assert t["go"]==(t["projected_all_in_s"]<=c["max_projection_s"] and max(peaks)<=c["peak_allocated_cap_mib"])
    assert t["limit_projection_s"]==c["max_projection_s"] and t["allocation_ceiling_s"]==c["reservation_s"]


def verify_aggregate(result,term,spec,stage,identifiers,root):
    require_keys(result,("models","baseline_untouched","mean_kam","mean_dot","paired_delta_em_f1",
          "paired_95pct_by_em_f1","per_seed_delta_em_f1","official_evaluate_json_crosscheck_all_models",
          "held_source_components","benchmark_decision_em","KAM_noninferiority","KAM_equivalence",
          "protocol_sha256","terminal_sha256"))
    models=result["models"]
    assert set(models)==set(identifiers) and result["held_source_components"]==256
    assert result["protocol_sha256"]==digest(stage/"protocol.json")
    assert result["terminal_sha256"]==digest(root/"terminal.json") and result["official_evaluate_json_crosscheck_all_models"] is True
    for row in models.values():
        require_keys(row,("official_em_f1","strict_signed_decimal_sensitivity","official_no_cap_credit_em_f1",
                          "no_response","cap_hits","per_domain","batches","p50_batch_s","peak_allocated_mib"))
        interval_pair(row["official_em_f1"],0,1)
        interval_pair(row["official_no_cap_credit_em_f1"],0,1)
        assert all(a<=b for a,b in zip(row["official_no_cap_credit_em_f1"],row["official_em_f1"],strict=True))
        assert 0<=row["strict_signed_decimal_sensitivity"]<=1
        assert row["batches"]==32
        safe_count(row["no_response"],256)
        safe_count(row["cap_hits"],256)
        nonnegative(row["p50_batch_s"])
        nonnegative(row["peak_allocated_mib"])
        assert set(row["per_domain"])=={"history","nfl"}
        for count in row["per_domain"].values():
            interval_pair(count,0,1)
        for index,value in enumerate(row["official_em_f1"]):
            approx(value,sum(row["per_domain"][domain][index]*n/256 for domain,n in spec["sample"]["benchmark"].items()))
        approx(row["official_em_f1"][0]*256,round(row["official_em_f1"][0]*256))
    seeds=spec["model"]["seeds"]
    recipe=spec["model"]["recipe"]
    values=lambda arm:[models[f"{s}-{recipe}-{arm}"]["official_em_f1"] for s in seeds]
    kam,dot=(values(arm) for arm in ("kam","dot"))
    assert result["baseline_untouched"]==models["0-untouched-pretrained"]["official_em_f1"]
    for name,arm in (("mean_kam",kam),("mean_dot",dot)):
        for x,y in zip(result[name],map(statistics.mean,zip(*arm,strict=True)),strict=True):
            approx(x,y)
    seeds_delta=result["per_seed_delta_em_f1"]
    assert len(seeds_delta)==3
    for actual,a,b in zip(seeds_delta,kam,dot,strict=True):
        for x,y,z in zip(actual,a,b,strict=True):
            approx(x,y-z)
    for x,y in zip(result["paired_delta_em_f1"],map(statistics.mean,zip(*seeds_delta,strict=True)),strict=True):
        approx(x,y)
    for ci in result["paired_95pct_by_em_f1"]:
        interval_pair(ci,-1,1)
        assert ci[0]<=ci[1]
    lo,hi=result["paired_95pct_by_em_f1"][0]
    em=result["paired_delta_em_f1"][0]
    floor=spec["primary"]["minimum_effect"]
    decision="KAM-superiority" if em>=floor and lo>0 else "KAM-deficit" if em<=-floor and hi<0 else "inconclusive"
    assert result["benchmark_decision_em"]==decision
    assert result["KAM_noninferiority"]==(lo>-floor)
    assert result["KAM_equivalence"]==(lo>=-floor and hi<=floor)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True,help="Sealed private run with terminal and timing receipts")
    p.add_argument("--aggregate",type=Path,help="Count-only result produced by the private local official scorer")
    p.add_argument("--sacct",type=Path,required=True,help="Exact scheduler TSV with documented pipe-delimited fields")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    stage=BASE/"source"/"stage-v1"
    spec=get(stage/"protocol.json")
    src=get(stage/"source-seal.json")
    identifiers=get(stage/"checkpoints.json")["models"]
    prep=get(BASE/"receipts"/"stage-attestation.json")
    identity=validate_slots(args.sacct,prep["job_id"])
    admission=args.run/"timing-admission.json"
    timing=get(admission)
    validate_timing(timing,spec,src,identifiers)
    tr=args.run/"terminal.json"
    terminal=get(tr)
    status=terminal["status"]
    allowed=("all-models-complete","preflight-stop","budget-stop")
    assert status in allowed
    details={"status":status,"timing_go":timing["go"],"complete_models":terminal["complete_models"],
              "terminal_sha256":digest(tr),"admission_sha256":digest(admission)}
    if status=="all-models-complete":
        assert timing["go"] and identity["state"]=="COMPLETED" and identity["exit_code"]=="0:0"
        assert terminal["complete_models"]==7 and terminal["benchmark_prompt_opened"] is True
        assert terminal["protocol_sha256"]==digest(stage/"protocol.json") and terminal["admission_sha256"]==digest(admission)
        assert set(terminal["output_sha256"])==set(identifiers) and all(
            len(x)==64 and int(x,16)>=0 for x in terminal["output_sha256"].values())
        assert args.aggregate is not None
        scored=get(args.aggregate)
        verify_aggregate(scored,terminal,spec,stage,identifiers,args.run)
        details.update({"official_scores":scored,"inference_output_file_commitments":terminal["output_sha256"],
                        "locally_scored_aggregate_sha256":digest(args.aggregate),
                        "benchmark_s":terminal["benchmark_s"],"program_s":terminal["program_s"]})
    else:
        assert args.aggregate is None
        if status=="preflight-stop":
            assert not timing["go"] and terminal["benchmark_prompt_opened"] is False
            assert terminal["complete_models"]==0
        else:
            assert timing["go"] and terminal["benchmark_prompt_opened"] is True
            safe_count(terminal["complete_models"],6)
    with args.output.open("x") as file:
        json.dump({"experiment":"E144","source_seal_sha256":digest(stage/"source-seal.json"),
                  "task_terminal":details,"scheduler":identity,"timing":timing},file,sort_keys=True,indent=2,allow_nan=False)
        file.write("\n")
    print("Verified a count-only E144 terminal receipt.")


if __name__=="__main__":
    main()
