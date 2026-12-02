"""Run sealed generated ranking coverage, either portable CPU or matching CUDA."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from design import (FULL, GAUGES, REGIMES, SEEDS, TOY, codebook, geometry,
                    identifiability, panel, pin, require)
from ranking import LEARNED, METHODS, fit_condition, predict, score

HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as out:
        json.dump(obj,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def save_arrays(path,arrays):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as out:
        np.savez(out,**arrays)
        out.flush()
        os.fsync(out.fileno())


def set_runtime(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if device=="cuda":
        require(torch.cuda.is_available() and torch.cuda.device_count()==1
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8",":16:8"),
                "CUDA mode requires one visible GPU and deterministic cuBLAS workspace config")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    return {"device":device,"torch":str(torch.__version__),"numpy":np.__version__,
            "precision":"binary64","CUDA_version":torch.version.cuda if device=="cuda" else None,
            "accelerator":torch.cuda.get_device_name(0) if device=="cuda" else None}


def ordinary_parent_receipt(codes,d,d0):
    return {"raw_query_codebook_sha256":pin(codes.query),"raw_key_codebook_sha256":pin(codes.key),
            "raw_canonical_factor_sha256":[pin(a) for a in codes.factors],
            "dev_feature_layout_sha256":{r:pin(v.feature_matrix()) for r,v in d.items()},
            "dev_label_sign_sha256":{f"{r}/{g}":pin(np.sign(v.targets(g)))
                         for r,v in d.items() for g in GAUGES},
            "valid_authoritative_independent_integer_scalar_margins":
                {f"{r}/{g}":pin(v.targets(g)) for r,v in d.items() for g in GAUGES}}


def bootstrap(array):
    require(array.ndim==2 and array.shape[0] in (1,5) and np.isfinite(array).all(),
            "incorrect matched seed/query bootstrap input")
    seeds,queries=array.shape
    r=np.random.Generator(np.random.PCG64(603131))
    draw_seed=r.integers(0,seeds,(8192,seeds))
    draw_groups=r.integers(0,queries,(8192,seeds,queries),dtype=np.int32)
    z=array[draw_seed[:,:,None],draw_groups].mean(axis=(1,2))
    return {"point_pp":float(array.mean()*100),"conditional_crossed_bootstrap_95_pp":
            (np.quantile(z,[.025,.975])*100).tolist(),
            "strict_positive_seed_count":int((array.mean(axis=1)>0).sum()),
            "per_seed_pp":(array.mean(axis=1)*100).tolist(),
            "resampling":"paired seed draw, then independently paired query index draws per sampled seed slot"}


def run(args):
    spec,seeds=(TOY,(603019,)) if args.toy else (FULL,SEEDS)
    args.out.mkdir(mode=0o700)
    runtime=set_runtime(args.device)
    start=perf_counter()
    shape=geometry(spec)
    prospect=digest(HERE/"PROTOCOL.md")
    code={name:digest(HERE/name) for name in ("design.py","ranking.py","run.py")}
    records={}
    data={}
    states={}
    for seed in seeds:
        c=codebook(seed,spec)
        # The common validation model can see diagonal type blocks only.
        d={r:panel(c,r) for r in (*REGIMES,"validation")}
        data[seed]=(c,d)
        records[str(seed)]={"source":ordinary_parent_receipt(c,d,shape),"fit":{}}
        for regime in REGIMES:
            for gauge in GAUGES:
                chosen,fit=fit_condition(d[regime],d["validation"],gauge,seed,spec,args.device)
                key=(seed,regime,gauge)
                states[key]=chosen
                records[str(seed)]["fit"][f"{regime}/{gauge}"]=fit
        first,second=(states[(seed,"blocked",g)] for g in GAUGES)
        require(all(pin(first[arm])==pin(second[arm]) for arm in LEARNED),
                "blocked gauge fit replay coefficients differ despite identical observations")
    file=args.out/"frozen-fit-only-states.npz"
    save_arrays(file,{f"{seed}/{r}/{g}/{arm}":v for (seed,r,g),d in states.items() for arm,v in d.items()})
    frozen_pin=digest(file)
    seal=args.out/"fit-release.json"
    save(seal,{"study":"ranked-query-key-coverage-v1","scope":"toy" if args.toy else "full",
               "source_spec":asdict(spec),"independent_seed_roster":list(seeds),
               "prospective_sha256":prospect,"source_pins":code,"runtime":runtime,
               "role_geometry":shape,"all_fit_states_sha256":frozen_pin,
               "fit_conditions":records,"total_expected_cells":len(seeds)*len(REGIMES)*len(GAUGES),
               "held_queries_scored_or_materialized":False})
    seal_pin=digest(seal)
    require(digest(file)==frozen_pin,"fit checkpoint digest changed before held")
    with np.load(file,allow_pickle=False) as frozen:
        states={key:{arm:frozen[f"{key[0]}/{key[1]}/{key[2]}/{arm}"] for arm in LEARNED}
                for key in states}
    output={}
    query_out={}
    for seed in seeds:
        c,old=data[seed]
        held={r:panel(c,r) for r in ("within","cross")}
        proof=identifiability({r:old[r] for r in REGIMES},old["validation"],held["within"],held["cross"],spec)
        output[str(seed)]={"source_geometry":proof,"metrics":{}}
        cross_blocked={}
        for regime in REGIMES:
            for gauge in GAUGES:
                combo=(seed,regime,gauge)
                arm_results={}
                for cohort,p in held.items():
                    out=predict(p,states[combo],gauge)
                    require(tuple(out)==METHODS,"matched fitting controls not exact")
                    if cohort=="cross" and regime=="blocked":
                        cross_blocked[gauge]=out
                    metrics={}
                    for arm,values in out.items():
                        story=score(p,values,gauge)
                        query_out[(seed,regime,gauge,cohort,arm)]=story.pop("sample_pair_per_query")
                        metrics[arm]=story
                    require(metrics["teacher_oracle"]["strict_both_orders_accuracy"]==1.
                            and metrics["fixed_slot"]["individual_strict_accuracy"]==.5
                            and metrics["fixed_slot"]["strict_both_orders_accuracy"]==0.
                            and metrics["query_only"]["strict_tie_rate"]==1.
                            and (cohort!="cross" or metrics["raw_dot"]["strict_tie_rate"]==1.),
                            "oracle, slot shortcut or disjoint dot test failed")
                    arm_results[cohort]=metrics
                output[str(seed)]["metrics"][f"{regime}/{gauge}"]=arm_results
        for arm in LEARNED:
            m=cross_blocked["canonical"][arm]
            n=cross_blocked["half_flip"][arm]
            require(pin(m)==pin(n),"counterfactual blocked held scores changed across unobserved gauges")
            first,second=(query_out[(seed,"blocked",g,"cross",arm)] for g in GAUGES)
            require(np.all(first+second<=1.+1e-15),"blocked cross-class two-world ceiling violated")
        output[str(seed)]["blocked_cross_scores_identical_all_learned_arms_both_gauges"]=True

    aggregate={}
    for cohort in ("within","cross"):
        aggregate[cohort]={}
        for method in METHODS:
            per={}
            for regime in REGIMES:
                effects=[]
                mirror=[]
                complete=[]
                nll=[]
                for seed in seeds:
                    values=[output[str(seed)]["metrics"][f"{regime}/{g}"][cohort][method] for g in GAUGES]
                    effects.append(np.mean([query_out[(seed,regime,g,cohort,method)] for g in GAUGES],axis=0))
                    mirror.extend(value["individual_strict_accuracy"] for value in values)
                    complete.extend(value["strict_all_candidate_pairs_per_query"] for value in values)
                    nll.extend(value["NLL"] for value in values)
                per[regime]=np.stack(effects)
                aggregate[cohort].setdefault(method,{})[regime]={
                    "strict_mirrored_pairs":float(per[regime].mean()),
                    "strict_individual_rows":float(np.mean(mirror)),
                    "strict_complete_query":float(np.mean(complete)),
                    "mean_pair_NLL":float(np.mean(nll))}
            comparison=bootstrap(per["covered"]-per["blocked"])
            aggregate[cohort][method]["covered_minus_blocked_paired"]=comparison

    rank=aggregate["cross"]["factorized"]
    compare=rank["covered_minus_blocked_paired"]
    passed=(rank["covered"]["strict_mirrored_pairs"]>=.80 and compare["point_pp"]>=15.
            and compare["conditional_crossed_bootstrap_95_pp"][0]>0 and compare["strict_positive_seed_count"]>=4)
    require(digest(file)==frozen_pin and digest(seal)==seal_pin,"development seal changed during assessment")
    result={"study":"ranked-query-key-coverage-v1","status":"complete","scope":"toy" if args.toy else "full",
            "runtime":runtime,"fit_release_sha256":seal_pin,"frozen_fit_state_sha256":frozen_pin,
            "source_pins":code,"prospective_sha256":prospect,
            "paired_seed_count":len(seeds),"per_seed_proofs_and_metrics":output,"cross_within_summary":aggregate,
            "primary_gate_passed":None if args.toy else bool(passed),
            "toy_is_separate_and_has_no_research_gate":args.toy,
            "application_wall_s":perf_counter()-start}
    save(args.out/"aggregate.safe.json",result)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    cli.add_argument("--toy",action="store_true")
    run(cli.parse_args())


if __name__=="__main__":
    main()
