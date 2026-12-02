"""Freeze fresh coverage doses, then fit and report the matched CPU experiment."""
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
STUDY="kam-e420-ranking-coverage-dose-v1"
E416={"design.py":"a98fc6fb183c890319a28b07a3150ad566d5c80b1144f51e10ae85c0211a8ea8",
      "ranking.py":"6925dae0d9c3172dde2c1ed267a5f161188036fc9d1fbc70a2071458864bc1ed"}
METHODS=("factorized","full","raw_dot","teacher_oracle")
BOOT_DRAWS=8192
BOOT_SEED=420131


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


for child,expected in E416.items():
    file=HERE/"e416"/child
    if not file.is_file() or file.is_symlink() or digest(file)!=expected:
        raise ValueError("E420 exact E416 source SHA mismatch")
sys.path.insert(0,str(HERE/"e416"))
import design
import ranking
import dose_design


def save(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600)
    with os.fdopen(fd,"w") as out:
        json.dump(data,out,sort_keys=True,allow_nan=False,indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def save_arrays(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600)
    with os.fdopen(fd,"wb") as out:
        np.savez(out,**data)
        out.flush()
        os.fsync(out.fileno())


def config(toy):
    return ((design.TOY,(dose_design.TOY_SEED,),dose_design.TOY_DOSES) if toy
            else (design.FULL,dose_design.SEEDS,dose_design.DOSES))


def prepare(toy):
    spec,seeds,doses=config(toy)
    material,details=dose_design.prepare(spec,seeds,doses)
    record={"study":STUDY,"scope":"toy" if toy else "full",
            "prospect_sha256":digest(HERE/"PROTOCOL.md"),
            "critical_module_sha256":{f:digest(HERE/f) for f in ("dose_design.py","run.py")},
            "inherited_E416_modules_sha256":E416,"specification":asdict(spec),"seeds":list(seeds),
            "doses":list(doses),"any_assessment_values_or_labels_materialized":False,
            "any_training_or_selection_performed":False,**details}
    return material,record


def init_cpu():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    return {"torch":str(torch.__version__),"numpy":np.__version__,"physical_device":"CPU",
            "threads":torch.get_num_threads(),"precision":"binary64"}


def train(panel,dev,gauge,seed,spec):
    x,v=(ranking.design_float(t,"full") for t in (panel,dev))
    y,z=(np.sign(t.targets(gauge)) for t in (panel,dev))
    both={"factorized":ranking.factor_path(x,y,"cpu",spec,seed),
          "full":ranking.convex_path(x,y,"cpu")}
    fitted={}
    receipts={}
    for name,path in both.items():
        fitted[name],receipts[name]=ranking.select(path,v,z,x,y)
    return fitted,receipts


def raw_scores(panel,state,gauge):
    x=ranking.design_float(panel,"full")
    out={k:ranking.mirrored(x@w) for k,w in state.items()}
    raw=np.sum(panel.query*(panel.left-panel.right),axis=-1).astype(np.float64)/design.FEATURE_SCALE**2
    out.update({"raw_dot":ranking.mirrored(raw),"teacher_oracle":ranking.mirrored(panel.scalar_margin(gauge))})
    return out


def groups(panel,margin,gauge):
    hit=(np.sign(panel.targets(gauge))[:,None]*np.array([1.,-1.])*margin>design.STRICT_THRESHOLD).all(axis=-1)
    raw=hit.reshape(len(np.unique(panel.group)),-1)
    return raw.mean(axis=-1),raw.all(axis=-1).astype(np.float64)


def draws(seeds,queries):
    rng=np.random.Generator(np.random.PCG64(BOOT_SEED))
    return (rng.integers(0,seeds,size=(BOOT_DRAWS,seeds)),rng.integers(0,queries,
                         size=(BOOT_DRAWS,seeds,queries),dtype=np.int32))


def bootstrap(array,selection):
    a,b=selection
    cross=array[a[:,:,None],b].mean(axis=(1,2))
    return {"point_pp":float(array.mean()*100),
            "conditional_crossed_bootstrap_95_pp":(100*np.quantile(cross,[.025,.975])).tolist(),
            "per_seed_pp":(array.mean(axis=1)*100).tolist(),
            "strict_positive_seeds":int((array.mean(axis=1)>0).sum())}


def summarize(every,metrics,spec,seeds,doses,first):
    chosen=draws(len(seeds),2*spec.vertices)
    result={}
    for role in ("cross","within"):
        result[role]={}
        for name in METHODS:
            current={}
            totals={}
            for dose in doses:
                items=[]
                points={}
                for gauge in design.GAUGES:
                    raw=[every[(s,dose,gauge,role,name)] for s in seeds]
                    items.append(np.stack(raw))
                    summaries=[metrics[str(s)][str(dose)][gauge][role][name] for s in seeds]
                    points[gauge]={"strict_both_orders":float(np.mean([m["strict_both_orders_accuracy"] for m in summaries])),
                        "complete_query":float(np.mean([m["strict_all_candidate_pairs_per_query"] for m in summaries])),
                        "mean_nll":float(np.mean([m["NLL"] for m in summaries])),
                        "strict_tie_rate":float(np.mean([m["strict_tie_rate"] for m in summaries]))}
                current[dose]=np.mean(items,axis=0)  # seed, metric, query
                totals[str(dose)]={"strict_both_orders":float(current[dose][:,0].mean()),
                    "complete_query":float(current[dose][:,1].mean()),"by_teacher_gauge":points}
            primary=None if first is None or first==doses[-1] else {
                label:bootstrap(current[doses[-1]][:,i]-current[first][:,i],chosen)
                for i,label in enumerate(("pair","complete_query"))}
            final_zero={label:bootstrap(current[doses[-1]][:,i]-current[0][:,i],chosen)
                        for i,label in enumerate(("pair","complete_query"))}
            adj={f"{a}_to_{b}":{label:bootstrap(current[b][:,i]-current[a][:,i],chosen)
                                 for i,label in enumerate(("pair","complete_query"))}
                 for a,b in zip(doses,doses[1:])}
            result[role][name]={"doses":totals,"adjacent":adj,
                "observed_non_decreasing_pair_curve":all(x["pair"]["point_pp"]>=-1e-12 for x in adj.values()),
                "observed_non_decreasing_complete_query_curve":all(x["complete_query"]["point_pp"]>=-1e-12 for x in adj.values()),
                "final_vs_first_full_rank":primary,"final_vs_zero":final_zero}
    return result


def gate(record,minimum):
    return (record is not None and record["pair"]["point_pp"]>=minimum
            and record["pair"]["conditional_crossed_bootstrap_95_pp"][0]>0
            and record["pair"]["strict_positive_seeds"]>=4)


def run(a):
    start=perf_counter()
    a.output.mkdir(mode=0o700)
    material,source=prepare(a.toy)
    pin=a.source_pin
    design.require(a.source.is_file() and not a.source.is_symlink() and digest(a.source)==pin
            and json.loads(a.source.read_text())==source,"E420 prespecified source manifest did not reproduce")
    spec,seeds,doses=config(a.toy)
    runtime=init_cpu()
    fit={}
    weights={}
    for seed in seeds:
        _,panels,validation=material[seed]
        fit[str(seed)]={}
        for dose in doses:
            fit[str(seed)][str(dose)]={}
            for g in design.GAUGES:
                values,receipts=train(panels[dose],validation,g,seed,spec)
                weights[(seed,dose,g)]=values
                fit[str(seed)][str(dose)][g]=receipts
        design.require(all(design.pin(weights[(seed,0,"canonical")][k])==design.pin(weights[(seed,0,"half_flip")][k])
                           for k in ("factorized","full")),"E420 blocked coefficient gauge replay drift")
    private=a.output/"fit-only-states.npz"
    save_arrays(private,{f"{s}/{d}/{g}/{k}":v for (s,d,g),w in weights.items() for k,v in w.items()})
    ledger=a.output/"fit-release.json"
    private_pin=digest(private)
    save(ledger,{"study":STUDY,"scope":source["scope"],"source_qualification_sha256":pin,"runtime":runtime,
            "all_fit_cells":len(weights),"fit_receipts":fit,"coefficient_file_sha256":private_pin,
            "any_assessment_values_or_labels_materialized":False})
    ledger_pin=digest(ledger)
    design.require(digest(private)==private_pin,"E420 unexplained fit seal drift")
    with np.load(private,allow_pickle=False) as f:
        weights={key:{k:f[f"{key[0]}/{key[1]}/{key[2]}/{k}"] for k in ("factorized","full")}
                 for key in weights}
    experiment={}
    q_metrics={}
    residual={}
    for seed in seeds:
        codes,_,_=material[seed]
        held={role:design.panel(codes,role) for role in ("cross","within")}
        design.require(np.array_equal(held["cross"].targets("canonical"),-held["cross"].targets("half_flip")),
                       "E420 missing strict cross opposite gauges")
        exact_bound=design.representation_bound(held["cross"],held["cross"].raw_delta)
        design.require(exact_bound["mixed_classes"]==0,"E420 accidental within-world collisions")
        experiment[str(seed)]={}
        for dose in doses:
            experiment[str(seed)][str(dose)]={}
            for g in design.GAUGES:
                state=weights[(seed,dose,g)]
                outcome={}
                for role,data in held.items():
                    scores=raw_scores(data,state,g)
                    grading={}
                    for method,values in scores.items():
                        pair,complete=groups(data,values,g)
                        q_metrics[(seed,dose,g,role,method)]=np.stack((pair,complete))
                        summary=ranking.score(data,values,g)
                        summary.pop("sample_pair_per_query")
                        grading[method]=summary
                    design.require(grading["teacher_oracle"]["strict_both_orders_accuracy"]==1.
                                   and (role!="cross" or grading["raw_dot"]["strict_tie_rate"]==1.),
                                   "E420 known oracle or raw cross-block tie drift")
                    outcome[role]=grading
                experiment[str(seed)][str(dose)][g]=outcome
        h=held["cross"]
        blocked={g:raw_scores(h,weights[(seed,0,g)],g) for g in design.GAUGES}
        for method in ("factorized","full"):
            design.require(design.pin(blocked["canonical"][method])==design.pin(blocked["half_flip"][method]),
                           "E420 no-data score changed across indistinguishable blocked gauges")
            q0=q_metrics[(seed,0,"canonical","cross",method)][0]
            q1=q_metrics[(seed,0,"half_flip","cross",method)][0]
            design.require(np.all(q0+q1<=1.+1e-15),"E420 strict blocked two-world correctness cap failed")
        residual[str(seed)]={"full_zero_dose_cross_max_abs_score":float(np.abs(blocked["canonical"]["full"]).max()),
                             "no_observed_cross_representation_collisions":True,
                             "absolute_cross_presentation_counts":exact_bound,
                             "blocked_fitted_coefficients_and_cross_scores_bit_equal":True}

    first=source["first_all_seed_full_design_rank_dose"]
    curves=summarize(q_metrics,experiment,spec,seeds,doses,first)
    primary=curves["cross"]["factorized"]
    design.require(digest(ledger)==ledger_pin and digest(private)==private_pin
                   and digest(a.source)==pin,"E420 immutable artifact changed during held analysis")
    save(a.output/"aggregate.safe.json",{"study":STUDY,"scope":source["scope"],"source_sha256":pin,
         "fit_seal_sha256":ledger_pin,"frozen_coefficients_sha256":private_pin,"runtime":runtime,
         "paired_seed_count":len(seeds),"bootstrap_seed":BOOT_SEED,"bootstrap_draws":BOOT_DRAWS,
         "first_all_seed_full_design_rank_dose":first,"curves":curves,"per_seed_metrics":experiment,
         "exact_gauge_and_residual_audit":residual,
         "primary_more_exposure_after_first_full_rank_gate":None if a.toy else bool(gate(primary["final_vs_first_full_rank"],2.)),
         "supporting_final_versus_zero_gate":None if a.toy else bool(gate(primary["final_vs_zero"],15.)),
         "application_wall_s":perf_counter()-start,
         "curve_claims_conditional_on_fixed_pair_graph_and_seed_roster":True})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","fit"))
    p.add_argument("--toy",action="store_true")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--source-pin")
    a=p.parse_args()
    if a.mode=="freeze":
        _,record=prepare(a.toy)
        save(a.output,record)
    else:
        run(a)


if __name__=="__main__":
    main()
