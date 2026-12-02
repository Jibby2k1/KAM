"""Label-blind freeze followed by a sealed generated rank-three validation study."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY="kam-e422-labelblind-full-rank-block-selection-v1"
E416={"design.py":"a98fc6fb183c890319a28b07a3150ad566d5c80b1144f51e10ae85c0211a8ea8",
      "ranking.py":"6925dae0d9c3172dde2c1ed267a5f161188036fc9d1fbc70a2071458864bc1ed"}
DRAW_SEED=422131
DRAWS=8192


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


for file,digest in E416.items():
    base=HERE/"e416"/file
    if not base.is_file() or base.is_symlink() or sha(base)!=digest:
        raise ValueError("E422 exact inherited E416 module bytes differ")
sys.path.insert(0,str(HERE/"e416"))
import design
import ranking
import schedule


def write(path,result):
    fd=os.open(path,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_weights(path,weights):
    fd=os.open(path,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600)
    with os.fdopen(fd,"wb") as f:
        np.savez(f,**weights)
        f.flush()
        os.fsync(f.fileno())


def options(toy):
    return (design.TOY,(schedule.TOY_SEED,)) if toy else (design.FULL,schedule.SEEDS)


def freeze(toy,clock=False):
    s,seeds=options(toy)
    receipts={}
    timings={}
    internal={}
    for seed in seeds:
        qk,arms,qual,monitor=schedule.choose_source(seed,s,warm_timing=clock)
        receipts[str(seed)]=qual
        internal[seed]=(qk,arms)
        if clock:
            timings[str(seed)]=monitor
    result={"study":STUDY,"scope":"toy" if toy else "full","registered_specification":asdict(s),
            "seeds":list(seeds),"ordered_schedule_names":list(schedule.SCHEDULES),
            "registered_all_model_cells":len(seeds)*len(schedule.SCHEDULES)*2,
            "protocol_sha256":sha(HERE/"PROTOCOL.md"),
            "local_source_sha256":{f:sha(HERE/f) for f in ("run.py","schedule.py")},
            "inherited_source_sha256":E416,"label_blind_training_dose":1,
            "any_teacher_signs_or_label_values_generated":False,
            "any_held_feature_rows_or_labels_generated":False,
            "scope_certification":receipts}
    return internal,result,timings


def init():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    return {"torch":str(torch.__version__),"numpy":np.__version__,"float":"binary64",
            "hardware":"CPU","threads":torch.get_num_threads()}


def infer(data,coef,gauge):
    scores=ranking.mirrored(ranking.design_float(data,"full")@coef)
    summary=ranking.score(data,scores,gauge)
    pair=summary.pop("sample_pair_per_query")
    choice=np.sign(data.targets(gauge))[:,None]*np.array([1.,-1.])*scores>design.STRICT_THRESHOLD
    complete=choice.all(axis=1).reshape(len(np.unique(data.group)),-1).all(axis=1)
    return np.stack((pair,complete.astype(np.float64))),summary


def draw(seed_len,n):
    g=np.random.Generator(np.random.PCG64(DRAW_SEED))
    return (g.integers(0,seed_len,(DRAWS,seed_len)),g.integers(0,n,(DRAWS,seed_len,n),dtype=np.int32))


def bootstrap(delta,index):
    s,g=index
    sample=delta[s[:,:,None],g].mean(axis=(1,2))
    return {"point_pp":100*float(delta.mean()),"conditional_paired_95_pp":(100*np.quantile(sample,[.025,.975])).tolist(),
            "per_seed_pp":(100*delta.mean(axis=1)).tolist(),
            "favorable_seeds":int((delta.mean(axis=1)>0).sum())}


def geom_comparison(metadata):
    outputs={}
    for key in ("sum_two_cross_logdet","minimum_cross_gram_eigenvalue","worst_cross_block_spectral_condition_number"):
        a=[]
        b=[]
        c=[]
        for receipt in metadata["scope_certification"].values():
            arms=receipt["all_schedules"]
            a.append(arms["logdet"][key])
            b.append(float(np.mean([arms[f"uniform{i}"][key] for i in range(schedule.UNIFORM_REPLICATES)])))
            c.append(arms["fixed_zero"][key])
        outputs[key]={"logdet_per_seed":a,"uniform_mean_per_seed":b,"fixed_zero_per_seed":c,
                      "logdet_mean":float(np.mean(a)),"uniform_mean":float(np.mean(b)),
                      "fixed_zero_mean":float(np.mean(c))}
    return outputs


def summarize(out,grid,roster,n):
    idx=draw(len(roster),n)
    result={}
    for role in ("cross","within"):
        counts={}
        metrics={}
        for arm in schedule.SCHEDULES:
            counts[arm]=np.stack([np.mean([grid[(s,arm,g,role)] for g in design.GAUGES],axis=0)
                                    for s in roster])
            v=counts[arm]
            metrics[arm]={"pair":float(v[:,0].mean()),"complete_query":float(v[:,1].mean()),
                "each_gauge":{g:{m:float(np.mean([out[str(s)][arm][g][role][m] for s in roster]))
                            for m in ("strict_both_orders_accuracy","strict_all_candidate_pairs_per_query",
                                      "strict_tie_rate","NLL")} for g in design.GAUGES}}
        uniform=np.mean([counts[f"uniform{i}"] for i in range(schedule.UNIFORM_REPLICATES)],axis=0)
        reference=counts["fixed_zero"]
        exp=counts["logdet"]
        result[role]={"absolute":metrics,
          "uniform_mean":{"pair":float(uniform[:,0].mean()),"complete_query":float(uniform[:,1].mean())},
          "paired_logdet_minus_uniform":{m:bootstrap(exp[:,i]-uniform[:,i],idx)
                                       for i,m in enumerate(("pair","complete_query"))},
          "paired_logdet_minus_fixed_zero":{m:bootstrap(exp[:,i]-reference[:,i],idx)
                                       for i,m in enumerate(("pair","complete_query"))},
          "per_seed_uniform_pair_accuracy_range":np.ptp(np.array(
              [counts[f"uniform{k}"][:,0].mean(axis=1) for k in range(schedule.UNIFORM_REPLICATES)]),axis=0).tolist()}
    return result


def fit(args):
    timer=perf_counter()
    require=design.require
    require(args.source.is_file() and not args.source.is_symlink() and sha(args.source)==args.source_pin,
            "E422 missing original pre-label source qualification")
    internal,frozen,_=freeze(args.toy)
    require(json.loads(args.source.read_text())==frozen,"E422 source-only schedule repro changed")
    spec,seeds=options(args.toy)
    args.output.mkdir(mode=0o700)
    runtime=init()
    mode={}
    weights={}
    fit_info={}
    duplicates={}
    for s in seeds:
        old,arms=internal[s]
        codes=design.codebook(s,spec)
        require(all(np.array_equal(x,y) for x,y in zip(old,(codes.query,codes.key),strict=True)),
                "E422 label-free and independent labeled codebooks disagree")
        validation=design.panel(codes,"validation")
        require(np.array_equal(validation.targets("canonical"),validation.targets("half_flip")),
                "E422 validation revealed gauge")
        v=ranking.design_float(validation,"full")
        inner={}
        duplicates[str(s)]=0
        for arm,chosen in arms.items():
            cases=schedule.room(spec,spec.diagonal_stop//2,chosen)
            d=schedule.labeled_panel(codes,cases)
            X=ranking.design_float(d,"full")
            inner[arm]={}
            for g in design.GAUGES:
                y=np.sign(d.targets(g))
                yv=np.sign(validation.targets(g))
                path=ranking.factor_path(X,y,"cpu",spec,s)
                weights[(s,arm,g)],inner[arm][g]=ranking.select(path,v,yv,X,y)
        for a,first in arms.items():
            for b,second in arms.items():
                if a<b and first==second:
                    require(all(design.pin(weights[(s,a,g)])==design.pin(weights[(s,b,g)]) for g in design.GAUGES),
                            "E422 identical schedule control gave a different model fit")
                    duplicates[str(s)]+=1
        mode[s]=codes
        fit_info[str(s)]={"per_schedule":inner,
                           "integer_teacher_pins_after_freeze":[design.pin(w) for w in codes.factors]}
    file=args.output/"frozen-fit-weights.npz"
    write_weights(file,{f"{s}/{a}/{g}":w for (s,a,g),w in weights.items()})
    private_pin=sha(file)
    fit_path=args.output/"fit-release.json"
    write(fit_path,{"study":STUDY,"scope":frozen["scope"],"pre_label_source_sha256":args.source_pin,
            "runtime":runtime,"total_cells":len(weights),"no_held_inputs_materialized_before_sealing":True,
            "fit_state_sha256":private_pin,"canonical_model_cells":fit_info,
            "identical_offset_arm_pairs_bitwise_checked":duplicates})
    fit_pin=sha(fit_path)
    require(sha(file)==private_pin,"E422 model seal changed before assessment")
    with np.load(file,allow_pickle=False) as staged:
        weights={key:staged[f"{key[0]}/{key[1]}/{key[2]}"] for key in weights}
    out={}
    grid={}
    for s in seeds:
        hold={r:design.panel(mode[s],r) for r in ("cross","within")}
        require(np.array_equal(hold["cross"].targets("canonical"),-hold["cross"].targets("half_flip")),
                "E422 held gauge sign did not reverse everywhere")
        out[str(s)]={}
        for arm in schedule.SCHEDULES:
            out[str(s)][arm]={}
            for g in design.GAUGES:
                expected={}
                for r,p in hold.items():
                    grid[(s,arm,g,r)],expected[r]=infer(p,weights[(s,arm,g)],g)
                out[str(s)][arm][g]=expected
    result=summarize(out,grid,seeds,2*spec.vertices)
    pair=result["cross"]["paired_logdet_minus_uniform"]["pair"]
    passed=pair["point_pp"]>=2. and pair["conditional_paired_95_pp"][0]>0. and pair["favorable_seeds"]>=4
    require(sha(fit_path)==fit_pin and sha(file)==private_pin and sha(args.source)==args.source_pin,
            "E422 sealed source or fitting moved during held assessment")
    write(args.output/"aggregate.safe.json",{"study":STUDY,"scope":frozen["scope"],"selection_prelabel_verified":True,
            "all_schedules_exact_full_design_rank":spec.dims**2,"runtime":runtime,
            "primary_gate_passed":None if args.toy else bool(passed),
            "source_sha256":args.source_pin,"fit_release_sha256":fit_pin,"choosen_weight_sha256":private_pin,
            "dose":1,"model_cells":len(weights),"resample_seed":DRAW_SEED,"resample_count":DRAWS,
            "scope_condition_diagnostics":geom_comparison(frozen),"held":result,
            "per_seed_paired_gauge_scorecards":out,"application_wall_s":perf_counter()-timer})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","fit"))
    p.add_argument("--toy",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--source-pin")
    p.add_argument("--timings",type=Path)
    a=p.parse_args()
    if a.mode=="freeze":
        q,d,t=freeze(a.toy,a.timings is not None)
        write(a.output,d)
        if a.timings is not None:
            write(a.timings,{"study":STUDY,"source_sha256":sha(a.output),"scope":d["scope"],
               "unit":"nanoseconds","underlying_thread_env":{k:os.environ.get(k) for k in (
                   "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
               "only_pre_materialized_chooser_no_model_or_data_materialization":True,"per_seed":t})
    else:
        fit(a)


if __name__=="__main__":
    main()
