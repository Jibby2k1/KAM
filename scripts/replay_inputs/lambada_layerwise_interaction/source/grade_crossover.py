"""Check old exact arithmetic after both seals, then emit paired descriptive crossover results."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write
from crossover import DIAGONAL, MODES
from grade import records as old_records, sort_roles
from run_crossover import STUDY
from runner import setup_inputs


OLD_SEAL="a48a994de7caa3dc83eaf9d584e3147090119ecb3d572e1620f773ba304f107d"
SEEDS=(731201,731211,731221)
DRAWS=8192
DRAW_SEED=505913
ABS=("full","local","TRR","TRS","TSR","TSS","SRR","SRS","SSR","SSS")
METRICS=("word_accuracy","word_nll","token_nll")
METRIC_SIGNS=np.array([-1.,1.,1.])
CONTROL=("local_minus_full","real_real_loss_minus_full_true_center")


def new_records(run,seal_pin,cfg,source,models):
    limits=read(HERE/"CROSSOVER_LIMITS.json")
    terminal=read(run/"terminal.json")
    require(terminal["status"]=="sealed-complete" and terminal["held_wire_opened"] and
            terminal["score_seal_sha256"]==seal_pin,"Complete E190 score run required")
    seal=checked(run/"score-seal.json",seal_pin)
    require(seal["study"]==STUDY and seal["modes"]==list(MODES) and seal["runtime"]==cfg["runtime"]
            and seal["same_e180_wire_sha256"]==source["held_wire_sha256"]
            and seal["source_receipt_sha256"]==cfg["source_receipt_sha256"]
            and seal["held_wire_opened_after_admission"] and seal["scorer_roles_available"] is False
            and seal["protocol_sha256"]==digest(HERE/"CROSSOVER_PROTOCOL.md")
            and seal["fixture_sha256"]==digest(HERE/"crossover-fixture.json"),"E190 changed custody or runtime")
    admit=checked(run/"timing-admission.json",seal["admission_sha256"])
    require(admit["go"] and not admit["held_wire_opened"] and not admit["roles_available"] and admit["modes"]==list(MODES)
            and admit["limits"]==limits and admit["projected_all_in_s"]<=limits["max_projected_s"]
            and admit["peak_observed_device_bytes"]<=limits["allocator_cap_bytes"],"E190 generated admission absent")
    expected={key(c) for c in cfg["checkpoints"]}
    require(set(seal["raw"])==set(admit["checkpoints"])==expected,"Checkpoint coverage changed")
    count=source["b8_batches_per_mode"]
    outputs={}
    same_shape=None
    for tag in sorted(expected):
        a=admit["checkpoints"][tag]["generated"]
        require(a["eight_modes_passed"] and a["exact_legacy_diagonals_and_controls"] and
                set(a["branches"])==set(MODES[2:]) and all(all(v is True for k,v in b.items() if k!="dtype")
                and b["dtype"]=="torch.bfloat16" for b in a["branches"].values()),"Transplant generated proof missing")
        x=checked(run/f"private-{tag}.json",seal["raw"][tag])
        slots=x["by_mode"]
        require(x["checkpoint"]==tag and x["adapter_sha256"]==models[tag]["adapter_sha256"]
                and x["held_wire_sha256"]==source["held_wire_sha256"]
                and set(slots)==set(x["seconds_by_mode"])==set(MODES)
                and x["batches_by_mode"]=={m:count for m in MODES}
                and max(x["peak"].values())<=limits["allocator_cap_bytes"],"Crossover raw scope changed")
        for rows in slots.values():
            require(len(rows)==cfg["rows"] and all(set(d)=={
                "word_nll","greedy_word","greedy_tokens","target_tokens","context_tokens","id"} and d["id"]==i
                and type(d["target_tokens"]) is int and d["target_tokens"]>0
                and type(d["context_tokens"]) is int and d["context_tokens"]>32
                and type(d["word_nll"]) in (int,float) and isfinite(d["word_nll"]) and d["word_nll"]>=0
                and type(d["greedy_tokens"]) is int and 0<=d["greedy_tokens"]<=d["target_tokens"]
                and d["greedy_word"]==int(d["greedy_tokens"]==d["target_tokens"]) for i,d in enumerate(rows)),
                "E190 row arithmetic malformed or incomplete")
            shape=[(d["context_tokens"],d["target_tokens"]) for d in rows]
            if same_shape is None:
                same_shape=shape
            require(same_shape==shape,"Phase denominators differ")
        outputs[tag]=slots
    require(sum(t for _,t in same_shape)==source["target_tokens"] and
            Counter(str(t) for _,t in same_shape)==Counter(source["target_token_histogram"]),
            "E190 target denominator mismatch")
    return outputs, same_shape


def diagonal_audit(new,old):
    structure={}
    for tag,arrays in new.items():
        structure[tag]={}
        for mode,m in DIAGONAL.items():
            left,right=arrays[mode],old[tag]["by_mode"][m]
            pairs=list(zip(left,right,strict=True))
            structure[tag][m]={"rows":len(pairs),"unequal_raw_arithmetic_rows":sum(a!=b for a,b in pairs),
                               "different_greedy_token_hits":sum(a["greedy_tokens"]!=b["greedy_tokens"] for a,b in pairs),
                               "max_abs_word_nll_delta":max(abs(a["word_nll"]-b["word_nll"]) for a,b in pairs)}
    exact=all(y["unequal_raw_arithmetic_rows"]==0 for x in structure.values() for y in x.values())
    return {"exact":exact,"by_checkpoint_and_original_mode":structure}


def orient(modes,truth):
    rows=[]
    inv={"a":"b","b":"a"}
    for i in range(len(modes["full"])):
        role=truth[str(i)]
        true_c=role["target_center"]
        true_n=role["target_neighbors"]
        c={"T":true_c,"S":inv[true_c]}
        n={"R":true_n,"S":inv[true_n]}
        arms=[x if x not in ABS[2:] else f"center_{c[x[0]]}_slot_{n[x[2]]}_content_{n[x[1]]}" for x in ABS]
        # Each absolute key is center, content, location.
        values=[modes[x][i] for x in arms]
        rows.append([[r["greedy_word"],r["word_nll"]] for r in values])
    return np.asarray(rows,dtype=float)


def loss_arms(total,n,token_count):
    # token NLL is a ratio of sums after both paired draws.
    return np.stack((total[...,0]/n,total[...,1]/n,total[...,1]/token_count),axis=-1)


def effects(scores):
    raw={m:scores[...,i,:] for i,m in enumerate(ABS)}
    data={}
    def diff(a,b):
        return METRIC_SIGNS*(raw[a]-raw[b])
    data[CONTROL[0]]=diff("local","full")
    data[CONTROL[1]]=diff("TRR","full")
    for center in ("T","S"):
        name="true_center" if center=="T" else "sham_center"
        v={x:diff(center+x[0],center+x[1]) for x in (
           ("SR","RR"),("SS","RS"),("RS","RR"),("SS","SR"))}
        a,b,c,d=v.values()
        data.update({name+"_content_at_real_location":a,name+"_content_at_sham_location":b,
                     name+"_location_at_real_content":c,name+"_location_at_sham_content":d,
                     name+"_content_average":(a+b)/2,name+"_location_average":(c+d)/2,
                     name+"_content_location_interaction":a-b})
    return data


def statistics(ref,paired,target_count,draws=DRAWS,seed=DRAW_SEED):
    n=len(ref)
    require(ref.shape==(n,10,2) and paired.shape==(3,2,n,10,2)
            and target_count.shape==(n,) and np.all(target_count>0),"Unaligned synthetic or real paired draws")
    obs_ref=loss_arms(ref.sum(0),n,target_count.sum())
    obs_paired=loss_arms(paired.mean(0).sum(1),n,target_count.sum())
    point_effects=(effects(obs_ref),effects(obs_paired))
    rng=np.random.default_rng(seed)
    ref_replicas=[]
    pair_replicas=[]
    for start in range(0,draws,64):
        size=min(64,draws-start)
        ii=rng.integers(0,n,size=(size,n))
        ss=rng.integers(0,3,size=(size,3))
        denom=target_count[ii].sum(1)
        ref_replicas.append(loss_arms(ref[ii].sum(1),n,denom[:,None]))
        # Tie both arms to the same sampled seeds and source groups.
        sample=paired[ss[:,:,None],:,ii[:,None,:],:,:].mean(axis=1).sum(axis=1)
        pair_replicas.append(loss_arms(sample,n,denom[:,None,None]))
    samples=[np.concatenate(ref_replicas),np.concatenate(pair_replicas)]
    sample_effects=[effects(s) for s in samples]
    seed_points=effects(loss_arms(paired.sum(axis=2),n,target_count.sum()))

    def describe(point,replicates):
        ci=np.quantile(replicates,[.025,.975],axis=0)
        return {m:{"point":float(point[i]),"conditional_95":[float(ci[0,i]),float(ci[1,i])]} for i,m in enumerate(METRICS)}

    return {"absolute":{arm:{m:describe(point[...,i,:], s[...,i,:]) for i,m in enumerate(ABS)}
                  for arm,point,s in (("untouched",obs_ref,samples[0]),
                    ("kam",obs_paired[0],samples[1][:,0]),("dot",obs_paired[1],samples[1][:,1]))},
            "contrasts":{name:{"untouched":describe(value,sample_effects[0][name]),
                     "kam":describe(point_effects[1][name][0],sample_effects[1][name][:,0]),
                     "dot":describe(point_effects[1][name][1],sample_effects[1][name][:,1]),
                     "kam_minus_dot":describe(point_effects[1][name][0]-point_effects[1][name][1],
                             sample_effects[1][name][:,0]-sample_effects[1][name][:,1]),
                     "kam_minus_dot_per_seed":(seed_points[name][:,0]-seed_points[name][:,1]).tolist()}
                  for name,value in point_effects[0].items()}}


def main(args):
    cfg=plan()
    source,_,models=setup_inputs(cfg)
    native,shape=new_records(args.new_run,args.seal_sha,cfg,source,models)
    old,old_shape,_=old_records(args.original_run,OLD_SEAL,cfg,source,models)
    require(shape==old_shape,"Historical diagonal denominators missing")
    parity=diagonal_audit(native,old)
    base={"study":STUDY,"original_source_decision":"fresh capacity stop; same-source diagnostic only",
          "source_group_count":source["groups"],"target_token_count":source["target_tokens"],
          "score_seal_sha256":args.seal_sha,"original_score_seal_sha256":OLD_SEAL,"diagonal_parity":parity,
          "raw_rows_exported":False,"confirmatory_generalization":False}
    if not parity["exact"]:
        write(args.output,{**base,"roles_opened":False,"status":"stop-original-arithmetic-parity"},sync=True)
        return
    truth=checked(args.roles,source["group_map_sha256"])
    sort_roles(truth,source)
    arrays={name:orient(data,truth) for name,data in native.items()}
    paired=np.asarray([[arrays[f"{s}-lower_lr_kl05-{arm}"] for arm in ("kam","dot")] for s in SEEDS])
    stats=statistics(arrays["0-untouched-pretrained"],paired,np.array([t for _,t in shape]))
    write(args.output,{**base,"roles_opened_only_after_both_seals_and_parity":True,"status":"descriptive-complete",
              "oriented_every_effect_for_improvement":True,"bootstrap":{"seed":DRAW_SEED,"draws":DRAWS},
              "paired_seed_order":SEEDS,"seed_vector_metric_order":METRICS,"statistics":stats},sync=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("new-run","original-run","roles","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--seal-sha",required=True)
    main(parser.parse_args())
