"""E225 separate custody grader, with exact E200 parity before the role sidecar."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from common import checked, key, read, require, validate_public, write
from grade import sort_roles
from grade_layerwise import parent_records, parity, scores
from causal_e225 import (ACTIVE, ARMS, HERE, MODES, ROLES, SITES, check_e222, configure, mode_name, numeric_pool, pool_pass, sha)

CELL_ORDER=("F00_sham_content_sham_slot","F01_sham_content_real_slot",
            "F10_real_content_sham_slot","F11_real_content_real_slot")
SCORED_ARMS=("no_op",*ARMS)
INV={"a":"b","b":"a"}


def read_seal(a,cfg,e214,source,models,e222,lock):
    t=read(a.run/"terminal.json")
    seal=checked(a.run/"score-seal.json",a.seal)
    l=lock["limits"]
    require(t["status"]=="score-sealed-awaiting-e200-parity" and t["grade_ready"] is True and t["held_wire_opened"] is True
            and t["score_seal_sha256"]==a.seal and 0<t["elapsed_seconds"]<l["application_s"]
            and seal["study"]==lock["study"] and seal["checkpoint"]==lock["model"] and seal["sites"]==list(SITES)
            and seal["protocol_sha256"]==sha(HERE/"PROTOCOL_E225.md") and seal["lock_sha256"]==sha(HERE/"E225_LOCK.json")
            and seal["e200_score_seal_sha256"]==lock["e200_score_seal_sha256"]
            and seal["same_e214_exploratory_blind_wire_sha256"]==source["held_wire_sha256"]
            and seal["runtime"]==cfg["runtime"] and seal["held_wire_opened_after_all_generated_gates"] is True
            and seal["native_pooled_gate_passed"] is True and seal["scorer_roles_available"] is False
            and seal["persisted_hidden_or_vocab_vectors"] is False,
            "E225 private receipt is not complete or changed source scope")
    external=check_e222(a.e222_receipt,seal["dependent_e222_sha256"],cfg,e214,source,e222,lock)
    a0=checked(a.run/"generated-admission.json",seal["admission_sha256"])
    shapes={str(r["ceiling"]):(r["rows"]+cfg["batch"]-1)//cfg["batch"] for r in validate_public(source,cfg)}
    require(a0["study"]==lock["study"] and a0["go"] is True and a0["numeric_go"] is True
            and a0["held_wire_opened"] is False and a0["scorer_roles_available"] is False and a0["limits"]==l
            and all(a0[k]==v for k,v in external.items())
            and 0<a0["projected_all_in_s"]<=l["max_projected_s"]
            and 0<a0["peak_observed_device_bytes"]<=l["allocator_cap_bytes"]
            and set(a0["width_receipts"])==set(shapes)
            and all(r["paired_no_hook_raw_exact"] and len(r["numeric_pass_each_warmed_attempt"])==l["repeated_shapes"]+1
                    and all(r["numeric_pass_each_warmed_attempt"]) and pool_pass(r["scalar_metrics"])
                    for r in a0["width_receipts"].values()),"generated E225 release gate or paired no-op absent")
    tag=key(lock["model"])
    x=checked(a.run/"private-untouched.json",seal["private_untouched_sha256"])
    require(set(x)=={"original","patched","batched_numeric","pooled_numeric","adapter_sha256","peak_device"}
            and x["adapter_sha256"]==models[tag]["adapter_sha256"]
            and 0<max(x["peak_device"].values())<=l["allocator_cap_bytes"],"historical adapter or device contract differs")
    original=x["original"]
    shape=scores(original,source)
    require(set(x["patched"])==set(SITES),"frozen intervention boundaries missing")
    for site in x["patched"].values():
        require(set(site)==set(ARMS),"rotated or projection comparator missing")
        for outputs in site.values():
            require(set(outputs)==set(ACTIVE) and scores({**outputs,"full":original["full"],"local":original["local"]},source)==shape,
                    "edited per-word scalar shape or source order differs")
    numeric=x["batched_numeric"]
    require(len(numeric)==lock["b8_batches"] and [r["batch_index"] for r in numeric]==list(range(len(numeric)))
            and Counter(str(r["width"]) for r in numeric)==Counter(shapes)
            and all(isfinite(r["seconds"]) and r["seconds"]>0 for r in numeric), "blinded numeric batch roster differs")
    pooled=numeric_pool(numeric,e222,lock["native_teacher_forced_steps"])
    require(pooled==x["pooled_numeric"] and pool_pass(pooled),"independent realized BF16 gate does not replay")
    return tag,x,pooled,seal


def oriented(records,roles,scope):
    code=[]
    for i in range(len(records["original"]["full"])):
        r=roles[str(i)]
        true=r["target_center"]
        real=r["target_neighbors"]
        center=true if scope=="true_center" else INV[true]
        sham=INV[real]
        code.append([mode_name(center,slot+content) for slot,content in (
             (sham,sham),(real,sham),(sham,real),(real,real))])
    result={}
    for site in SITES:
        result[site]={}
        for arm in SCORED_ARMS:
            source=records["original"] if arm=="no_op" else records["patched"][site][arm]
            values=[[source[m][i] for m in seq] for i,seq in enumerate(code)]
            result[site][arm]=np.asarray([[[r["word_nll"],r["greedy_word"]] for r in row] for row in values])
    return result


def vectors(tables):
    """Shared per-word paired outcomes, including both centers and both sites."""
    cells={}; derived={}
    for ref,scopes in tables.items():
        cells[ref]={};derived[ref]={}
        for name,arms in scopes.items():
            cells[ref][name]={}
            metrics={}
            for arm,z in arms.items():
                v=z[...,0]
                g=z[...,1]
                cells[ref][name][arm]={c:{"mean_word_nll":v[:,i],"greedy_exact_word":g[:,i]} for i,c in enumerate(CELL_ORDER)}
                metrics[arm]=(v[:,3], v[:,1]+v[:,2]-v[:,0]-v[:,3], g[:,3])
            n,p,s=(metrics[t] for t in SCORED_ARMS)
            derived[ref][name]={
                "true_joint_projected_minus_rotated_word_nll":p[0]-s[0],
                "projected_minus_no_op_word_nll":p[0]-n[0],
                "rotated_minus_no_op_word_nll":s[0]-n[0],
                "interaction_rotated_minus_projected":s[1]-p[1],
                "interaction_no_op_minus_projected":n[1]-p[1],
                "interaction_no_op_minus_rotated":n[1]-s[1],
                "interaction_no_op":n[1],"interaction_projected":p[1],"interaction_rotated":s[1],
                "greedy_word_exact_penalty_no_op_minus_projected":n[2]-p[2],
                "greedy_word_exact_penalty_rotated_minus_projected":s[2]-p[2]}
    contrast={site:{m:derived["true_center"][site][m]-derived["sham_center"][site][m] for m in derived["true_center"][site]}
              for site in SITES}
    return {"absolute_oriented_cell_scores":cells,"within_center_paired_contrasts":derived,"true_minus_sham_center_descriptive":contrast}


def aggregate(tree,lock):
    stats=[]
    def encode(x):
        if isinstance(x,dict):
            return {k:encode(v) for k,v in x.items()}
        stats.append(x)
        return len(stats)-1
    structure=encode(tree)
    data=np.stack(stats,axis=1)
    require(data.shape[0]==lock["native_words"] and np.isfinite(data).all(),"aggregate is not on fixed word denominator")
    n=len(data)
    sample=lock["paired_source_draws"]
    rng=np.random.default_rng(sample["seed"])
    draws=[]
    for start in range(0,sample["count"],128):
        indices=rng.integers(n,size=(min(128,sample["count"]-start,128),n))
        weights=np.stack([np.bincount(r,minlength=n) for r in indices])
        draws.append(weights @ data / n)
    limits=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    point=data.mean(0)

    def decode(t):
        if isinstance(t,dict):
            return {k:decode(v) for k,v in t.items()}
        return {"point":float(point[t]),"conditional_paired_95":limits[:,t].tolist()}
    return decode(structure)


def decision(result,lock):
    y=result["within_center_paired_contrasts"]["true_center"][SITES[0]]
    gates={}
    for c in ("true_joint_projected_minus_rotated_word_nll","interaction_rotated_minus_projected"):
        stat=y[c]
        gates[c]=stat["point"]>=lock["practical_nll_nats_per_word"] and stat["conditional_paired_95"][0]>0.
    gates["same_direction_under_no_op_references"]=y["projected_minus_no_op_word_nll"]["point"]>0. and (
        y["interaction_no_op_minus_projected"]["point"]>0.)
    return {"primary_site":SITES[0],"primary_scope":"true center",
            "practical_nats_per_word":lock["practical_nll_nats_per_word"],"both_co_endpoints_and_baselines_passed":all(gates.values()),
            "gates":gates,"greedy_secondary_shamcenter_and_L7_do_not_gate":True}


def grade(a):
    cfg,parent,e214,source,_,models,e222,lock=configure()
    tag,private,pooled,seal=read_seal(a,cfg,e214,source,models,e222,lock)
    previous=parent_records(a.e200_run,cfg,parent,{**e214,"checkpoints":[lock["model"]]},source,models)
    audit=parity({tag:{"by_mode":private["original"]}},previous)
    require(audit["rows"]==source["rows"]*len(MODES)==2560,"historical parity missed an original word mode")
    receipt={"study":lock["study"],"cohort":lock["source_role"],"native_words":lock["native_words"],
            "native_teacher_forced_steps":lock["native_teacher_forced_steps"],"historical_scalar_parity":audit,
            "e222_generated_dependency_sha256":seal["dependent_e222_sha256"],
            "e200_historical_score_seal_sha256":lock["e200_score_seal_sha256"],"e225_score_seal_sha256":a.seal,
            "frozen_sites":SITES,"runtime":seal["runtime"],"pooled_blind_numeric_gate":pooled,
            "aggregate_only":True,"fresh_generalization":False,"general_depth_or_adapter_mechanism_claim":False}
    if not audit["passed"]:
        print("E225 parity stop",write(a.output,{**receipt,"status":"stop-e200-exact-parity","roles_opened":False},sync=True))
        raise SystemExit(2)
    roles=checked(a.roles,source["group_map_sha256"])
    sort_roles(roles,source)
    result=aggregate(vectors({c:oriented(private,roles,c) for c in ROLES}),lock)
    print("E225 exploratory aggregate",write(a.output,{**receipt,"status":"exploratory-complete",
                   "scorer_role_read_after_all_gates_and_historical_parity":True,"conditional_bootstrap":lock["paired_source_draws"],
                   "practical_primary_decision":decision(result,lock),**result},sync=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("e200-run","run","roles","output","e222-receipt"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seal",required=True)
    grade(p.parse_args())
