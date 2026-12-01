"""Check a sealed TabFact scheduler/timing/official score bundle without opening per-row outputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose,isfinite
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/"source"/"stage-v1"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def fixed_pairs(p):
    return {f"{s}-{p['model']['recipe']}-{a}" for s in p["model"]["seeds"] for a in ["kam","dot"]}|{
           "0-untouched-pretrained"}


def check_time(t,p):
    assert set(t)=={"go","projected_all_in_s","projected_main_s","preflight_elapsed_s","batch_size",
                "timed_width","benchmark_batches_per_model","checkpoints","benchmark_prompts_deserialized_before_timing_pass"}
    assert t["benchmark_prompts_deserialized_before_timing_pass"] is False
    assert (t["timed_width"],t["batch_size"],t["benchmark_batches_per_model"])==(1768,4,999)
    assert set(t["checkpoints"])==fixed_pairs(p)
    expected,cap=0.,0.
    for x in t["checkpoints"].values():
        assert set(x)=={"measured_b4_batch_s","load_s","unload_s","peak_allocated_mib"}
        dt=x["measured_b4_batch_s"]
        assert len(dt)==9 and all(isfinite(v) and v>=0 for v in [*dt,x["load_s"],x["unload_s"],x["peak_allocated_mib"]])
        expected+=999*max(dt)+x["load_s"]+x["unload_s"]
        cap=max(cap,x["peak_allocated_mib"])
    c=p["timing"]
    assert isfinite(t["preflight_elapsed_s"]) and t["preflight_elapsed_s"]>=0
    assert isclose(t["projected_main_s"],c["multiplier"]*expected,abs_tol=1e-8)
    assert isclose(t["projected_all_in_s"],t["preflight_elapsed_s"]+t["projected_main_s"]+c["decommission_s"],abs_tol=1e-8)
    assert t["go"]==(cap<=c["max_peak_mib"] and t["projected_all_in_s"]<=c["max_projected_all_in_s"])


def scheduler(path,job):
    lines=[x.split("|") for x in path.read_text().splitlines() if x]
    record=[x for x in lines if x[0]==job]
    assert len(record)==1
    ident,state,exit_code,elapsed,limit,tres,account,partition=record[0][:8]
    g={k:int(v) for k,v in (a.split("=") for a in tres.split(",") if "=" in a) if k.startswith("gres/gpu")}
    assert g and set(g.values())=={1}
    assert (int(limit),account,partition)==(60,"joel.harley","hpg-rtx6000")
    return {"id":ident,"state":state,"exit_code":exit_code,"elapsed_seconds":int(elapsed),
            "gpu_count":1,"accounting_sha256":sha(path)}


def bounded_count(x,ceiling):
    assert type(x) is int and 0<=x<=ceiling


def validate_score(s,p,terminal):
    schema={"experiment","author_legacy_denominator","author_release_denominator","cluster_count",
            "whole_table_matched_models","fixed_validation_majority","legacy_paired_kam_minus_dot",
            "pair_semantic_score_invariant_to_view_evaluation_order","stage_protocol_sha256","task_terminal_sha256"}
    assert set(s)==schema and s["experiment"]=="E149"
    assert s["task_terminal_sha256"]==sha(terminal) and s["stage_protocol_sha256"]==sha(STAGE/"protocol.json")
    assert (s["author_legacy_denominator"],s["author_release_denominator"],s["cluster_count"])==(1997,1998,292)
    assert s["pair_semantic_score_invariant_to_view_evaluation_order"]
    names=s["whole_table_matched_models"]
    assert set(names)==fixed_pairs(p)
    cats=read(ROOT/"receipts"/"scorer-seal.json")["strata_counts_legacy"]
    for x in names.values():
        assert set(x)=={"legacy_correct","released_correct","legacy_per_label","legacy_order0_correct",
                 "legacy_order1_correct","legacy_both_orders_correct","legacy_ties","legacy_metadata_categories",
                 "batch_p50_s","peak_allocated_mib"}
        for n in ("legacy_correct","legacy_order0_correct","legacy_order1_correct","legacy_both_orders_correct","legacy_ties"):
            bounded_count(x[n],1997)
        bounded_count(x["released_correct"],1998)
        assert x["released_correct"]-x["legacy_correct"] in (0,1)
        assert x["legacy_both_orders_correct"]<=min(x["legacy_order0_correct"],x["legacy_order1_correct"],x["legacy_correct"])
        assert x["legacy_correct"]+x["legacy_ties"]<=1997
        assert all(isfinite(v) and v>=0 for v in (x["batch_p50_s"],x["peak_allocated_mib"]))
        lab=x["legacy_per_label"]
        assert {k:y["statements"] for k,y in lab.items()}=={"0":1009,"1":988}
        assert sum(y["correct"] for y in lab.values())==x["legacy_correct"]
        for k,y in lab.items():
            assert set(y)=={"correct","statements"}
            bounded_count(y["correct"],y["statements"])
        meta=x["legacy_metadata_categories"]
        assert set(meta)==set(cats)
        for k,groups in meta.items():
            assert {tag:z["statements"] for tag,z in groups.items()}==cats[k]
            assert sum(z["correct"] for z in groups.values())==x["legacy_correct"]
            for v in groups.values():
                assert set(v)=={"correct","statements"}
                bounded_count(v["correct"],v["statements"])
    m=s["fixed_validation_majority"]
    assert m=={"decision":1,"legacy_correct":988,"released_correct":989,
               "validation_class_counts":{"0":6314,"1":6478}}
    recipe=p["model"]["recipe"]
    delta=[(names[f"{seed}-{recipe}-kam"]["legacy_correct"]-names[f"{seed}-{recipe}-dot"]["legacy_correct"])/1997
           for seed in p["model"]["seeds"]]
    r=s["legacy_paired_kam_minus_dot"]
    assert set(r)=={"point","paired_95pct","per_seed","superiority"}
    assert len(r["per_seed"])==3 and all(isclose(x,y,abs_tol=1e-14) for x,y in zip(delta,r["per_seed"],strict=True))
    assert isclose(r["point"],mean(delta),abs_tol=1e-14)
    lo,hi=r["paired_95pct"]
    assert -1<=lo<=hi<=1
    assert r["superiority"]==(r["point"]>=.03 and lo>0 and sum(x>0 for x in delta)>=2)


def replay(a):
    p=read(STAGE/"protocol.json")
    stage=read(ROOT/"receipts"/"hpg-dispatch.json")
    acct=scheduler(a.sacct,stage["job_id"])
    run=a.run
    path=run/"terminal.json"
    job=read(path)
    assert job["status"] in ("complete","timing-stop","timing-interrupted","budget-stop")
    timing=None
    tp=run/"timing-admission.json"
    if job["status"]!="timing-interrupted":
        timing=read(tp)
        check_time(timing,p)
    note={"state":job["status"],"completed_models":job["completed_models"],"terminal_sha256":sha(path)}
    if job["status"]=="complete":
        assert acct["state"]=="COMPLETED" and acct["exit_code"]=="0:0"
        assert job["completed_models"]==7 and job["benchmark_prompts_deserialized"] and timing["go"]
        assert job["protocol_sha256"]==sha(STAGE/"protocol.json") and job["admission_sha256"]==sha(tp)
        assert set(job["outputs"])==fixed_pairs(p) and all(len(v)==64 and int(v,16)>=0 for v in job["outputs"].values())
        assert a.aggregate is not None
        qualified=read(a.aggregate)
        validate_score(qualified,p,path)
        note.update({"scores":qualified,"raw_output_commitments":job["outputs"],
                     "score_sha256":sha(a.aggregate)})
    else:
        assert a.aggregate is None
        if job["status"] in ("timing-stop","timing-interrupted"):
            assert job["completed_models"]==0 and not job["benchmark_prompts_deserialized"]
            if job["status"]=="timing-stop":
                assert timing is not None and not timing["go"]
        else:
            assert timing["go"] and job["benchmark_prompts_deserialized"]
            bounded_count(job["completed_models"],6)
    with a.output.open("x") as f:
        json.dump({"experiment":"E149","scheduler":acct,"terminal":note,"timing":timing},f,
                  sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--sacct",type=Path,required=True)
    p.add_argument("--aggregate",type=Path)
    p.add_argument("--output",type=Path,required=True)
    replay(p.parse_args())
