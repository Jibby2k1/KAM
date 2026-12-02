"""Seal exact label-free schedules, then test directional ranking transfer."""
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
STUDY="kam-e423-directional-leverage-ranking-v1"
PINS={"e416/design.py":"a98fc6fb183c890319a28b07a3150ad566d5c80b1144f51e10ae85c0211a8ea8",
      "e416/ranking.py":"6925dae0d9c3172dde2c1ed267a5f161188036fc9d1fbc70a2071458864bc1ed",
      "schedule.py":"7516b1eb894fbc0aa8a237ed9fc1a2af5f96be8f9dc28d83c86607c283bffe17"}
SEED_BOOT=423131
DRAWS=8192
ROLES=("shifted_target","ordinary_target","ordinary_reverse","ordinary_within")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


for file,value in PINS.items():
    path=HERE/file
    if not path.is_file() or path.is_symlink() or digest(path)!=value:
        raise ValueError("E423 exact inherited stage hash differed")
sys.path.insert(0,str(HERE/"e416"))
import design
import ranking
import schedule
import directional


def write(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump(data,f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def arrays(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f:
        np.savez(f,**data)
        f.flush()
        os.fsync(f.fileno())


def setting(toy):
    return (design.TOY,(directional.TOY,)) if toy else (design.FULL,directional.SEEDS)


def freeze(toy):
    context,seeds=setting(toy)
    frozen={}
    clocks={}
    draft={}
    for s in seeds:
        qk,arms,inv,secure,timing=directional.select(s,context)
        frozen[s]=(qk,arms,inv)
        clocks[str(s)]={"directed_exact_decomposition_s":timing}
        draft[str(s)]=secure
    seal={"study":STUDY,"scope":"toy" if toy else "full","source_sha256":dict(PINS),
          "prospective_sha256":digest(HERE/"PROTOCOL.md"),
          "source_modules":{n:digest(HERE/n) for n in ("run.py","directional.py")},
          "source_spec":asdict(context),"registered_seeds":list(seeds),"fixed_target_type":0,
          "deployment_axis_scales_for_both_query_and_key":directional.scales(context.half).tolist(),
          "externally_specified_covariance_diag_integer_weights":directional.kappa(context.half).tolist(),
          "teacher_labels_fit_or_evaluation_view_created_before_schedule":False,"prelabel":draft,
          "exact_objective_disagreement_fixture":directional.counterexample()}
    return frozen,seal,clocks


def setup():
    import torch
    from sympy import __version__ as sympy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    return {"CPU":True,"num_threads":torch.get_num_threads(),"torch":str(torch.__version__),
            "numpy":str(np.__version__),"sympy":str(sympy),"arithmetic":"binary64 optimization and integer geometry"}


def grade(panel,w,g):
    x=ranking.design_float(panel,"full")
    p=ranking.mirrored(x@w)
    summary=ranking.score(panel,p,g)
    row=summary.pop("sample_pair_per_query")
    truth=ranking.mirrored(np.sign(panel.targets(g)))
    complete=(p*truth>design.STRICT_THRESHOLD).all(axis=1).reshape(len(row),-1).all(axis=1)
    return np.stack((row,complete.astype(np.float64)),axis=0),summary


def bootstrap(values):
    rng=np.random.Generator(np.random.PCG64(SEED_BOOT))
    seeds,queries=values.shape
    paired=rng.integers(0,seeds,(DRAWS,seeds))
    source=rng.integers(0,queries,(DRAWS,seeds,queries),dtype=np.int32)
    distribution=values[paired[:,:,None],source].mean(axis=(1,2))
    return {"point_pp":100.*float(values.mean()),"conditional_crossed_95_pp":(100*np.quantile(distribution,[.025,.975])).tolist(),
            "per_seed_pp":(100*values.mean(axis=1)).tolist(),"favorable_seeds":int((values.mean(axis=1)>0).sum())}


def review(held,counts,seeds,arm_names):
    out={}
    for role in ROLES:
        arm_paired={}
        points={}
        for name in arm_names:
            arm_paired[name]=np.stack([np.mean([counts[(seed,name,g,role)] for g in design.GAUGES],axis=0)
                                       for seed in seeds])
            v=arm_paired[name]
            points[name]={"strict_both_order_pair_accuracy":float(v[:,0].mean()),
                          "strict_complete_query_accuracy":float(v[:,1].mean()),
                          "mean_nll":float(np.mean([held[str(s)][name][g][role]["NLL"] for s in seeds for g in design.GAUGES]))}
        uniform=np.mean([arm_paired[n] for n in arm_names if n.startswith("uniform")],axis=0)
        named={"logdet":arm_paired["logdet"],"uniform":uniform}
        compare={k:{m:bootstrap(arm_paired["weighted"][:,i]-v[:,i]) for i,m in
                                       enumerate(("pair","complete_query"))} for k,v in named.items()}
        out[role]={"arm_scores":points,"uniform_mean":{
            "strict_both_order_pair_accuracy":float(uniform[:,0].mean()),
            "strict_complete_query_accuracy":float(uniform[:,1].mean())},
            "weighted_minus_controls":compare}
    return out


def leverage_value(o):
    from fractions import Fraction
    return Fraction(o["exact_numerator"],o["exact_denominator"])


def compare_leverage(prelabel,observed,seeds,arms):
    from fractions import Fraction
    scopes=("predeclared_workload","ordinary_realized","shifted_realized")
    summary={}
    for role in scopes:
        p=[]
        for s in seeds:
            def for_arm(m):
                r=(prelabel[str(s)]["arm_layouts"][m]["target_direction_external_leverage"] if role==scopes[0]
                   else observed[str(s)][role][m])
                return leverage_value(r)
            a,b=map(for_arm,("weighted","logdet"))
            uniform=[for_arm(x) for x in arms if x.startswith("uniform")]
            u=sum(uniform,Fraction())/len(uniform)
            p.append((a,b,u))
        names=("weighted","logdet","uniform_mean")
        pooled=[sum(col,Fraction())/len(seeds) for col in zip(*p,strict=True)]
        summary[role]={"mean_external_or_empirical_unit_trace_leverage":{
            k:directional.fraction_report(q) for k,q in zip(names,pooled,strict=True)},
            "weighted_reduction_vs_logdet_percent":float(100*(1-pooled[0]/pooled[1])),
            "per_seed_weighted_below_logdet":sum(x<y for x,y,_ in p)}
    return summary


def fit(a):
    t=perf_counter()
    require=design.require
    require(a.source.is_file() and not a.source.is_symlink() and digest(a.source)==a.source_pin,
            "E423 no exact pre-label source freeze")
    ready,seal,_=freeze(a.toy)
    require(json.loads(a.source.read_text())==seal,"E423 exact pre-label schedule failed independent replay")
    spec,seeds=setting(a.toy)
    runtime=setup()
    a.output.mkdir(mode=0o700)
    cells={}
    fits={}
    codes={}
    equal_schedule_pairs={}
    names=directional.roles(spec)
    for s in seeds:
        qk,arms,_=ready[s]
        source=design.codebook(s,spec)
        require(all(np.array_equal(x,y) for x,y in zip(qk,(source.query,source.key),strict=True)),
                "E423 label-free and label-phase source codebooks differ")
        dev=design.panel(source,"validation")
        require(np.array_equal(dev.targets("canonical"),dev.targets("half_flip")),"E423 validation leaks teacher gauge")
        v=ranking.design_float(dev,"full")
        fits[str(s)]={}
        codes[s]=source
        for name,offset in arms.items():
            table=schedule.room(spec,spec.diagonal_stop//2,offset)
            fit_panel=schedule.labeled_panel(source,table)
            X=ranking.design_float(fit_panel,"full")
            by_gauge={}
            for gauge in design.GAUGES:
                y=np.sign(fit_panel.targets(gauge))
                z=np.sign(dev.targets(gauge))
                trial=ranking.factor_path(X,y,"cpu",spec,s)
                cells[(s,name,gauge)],by_gauge[gauge]=ranking.select(trial,v,z,X,y)
            fits[str(s)][name]=by_gauge
        same=sum(1 for i,n in enumerate(names) for m in names[i+1:]
                 if arms[n]==arms[m] and verify_same(s,n,m,cells))
        equal_schedule_pairs[str(s)]=same
    state=a.output/"fit-state.npz"
    arrays(state,{f"{s}/{arm}/{g}":c for (s,arm,g),c in cells.items()})
    weights_pin=digest(state)
    release=a.output/"fit-release.json"
    write(release,{"study":STUDY,"scope":seal["scope"],"prelabel_source_sha256":a.source_pin,
                   "actual_runtime":runtime,"state_sha256":weights_pin,
                   "all_scheduled_cells":len(cells),"held_inputs_or_labels_opened":False,
                   "fits":fits,"same_schedule_bit_parity_pairs":equal_schedule_pairs})
    release_pin=digest(release)
    require(digest(state)==weights_pin,"E423 training state drift")
    with np.load(state,allow_pickle=False) as f:
        cells={k:f[f"{k[0]}/{k[1]}/{k[2]}"] for k in cells}
    outputs={}
    counts={}
    leverage={}
    for seed in seeds:
        context=codes[seed]
        cross=design.panel(context,"cross")
        panels={"shifted_target":directional.target_rows(cross,context,shifted=True),
                "ordinary_target":directional.target_rows(cross,context),
                "ordinary_reverse":directional.target_rows(cross,context,side=1),
                "ordinary_within":design.panel(context,"within")}
        require(np.array_equal(panels["shifted_target"].cases,panels["ordinary_target"].cases),
                "E423 ordinary and shifted changed underlying held candidate edges")
        _,arms,inv=ready[seed]
        h=spec.half
        leverage[str(seed)]={}
        for role, cohort in (("ordinary_realized","ordinary_target"),("shifted_realized","shifted_target")):
            mat=panels[cohort].feature_matrix().reshape(-1,spec.dims,spec.dims)[:,:h,h:].reshape(-1,h*h)
            leverage[str(seed)][role]={m:directional.fraction_report(directional.empirical_prior(inv[arms[m][0]],mat))
                                      for m in names}
        outputs[str(seed)]={}
        for method in names:
            outputs[str(seed)][method]={}
            for gauge in design.GAUGES:
                metrics={}
                for role,panel in panels.items():
                    vector,summary=grade(panel,cells[(seed,method,gauge)],gauge)
                    counts[(seed,method,gauge,role)]=vector
                    metrics[role]=summary
                outputs[str(seed)][method][gauge]=metrics
    final=review(outputs,counts,seeds,names)
    compare=final["shifted_target"]["weighted_minus_controls"]["logdet"]["pair"]
    gate=compare["point_pp"]>=2 and compare["conditional_crossed_95_pp"][0]>0 and compare["favorable_seeds"]>=4
    exact_leverage=compare_leverage(seal["prelabel"],leverage,seeds,names)
    changed=sum(v["weighted_and_logdet_target_choices_differ"] for v in seal["prelabel"].values())
    require(digest(a.source)==a.source_pin and digest(release)==release_pin and digest(state)==weights_pin,
                   "E423 a frozen artifact changed during held view construction")
    result={"study":STUDY,"scope":seal["scope"],"exact_prelabeled_source_sha256":a.source_pin,
          "fit_release_sha256":release_pin,"frozen_model_states_sha256":weights_pin,"runtime":runtime,
          "weighted_and_logdet_schedules_differ_count":changed,
          "primary_shifted_weighted_vs_logdet_sign_gate":None if a.toy else bool(gate),
          "matched_readouts":final,"exact_leverage":exact_leverage,"per_seed_realized_leverage":leverage,
          "all_held_metrics_by_seed":outputs,"primary_bootstrap_seed":SEED_BOOT,"primary_bootstrap_draws":DRAWS,
          "application_wall_s":perf_counter()-t,"scope_exploratory_matched_transformation":True}
    write(a.output/"aggregate.safe.json",result)


def verify_same(seed,a,b,cells):
    design.require(all(design.pin(cells[(seed,a,g)])==design.pin(cells[(seed,b,g)]) for g in design.GAUGES),
                   "E423 duplicate schedule did not reproduce the same selected parameters")
    return True


def failed_toy_receipt(path):
    # Diagnose the explicitly registered failed toy by count only. Do not fit/preregister a substitute.
    spec,seeds=setting(True)
    rng=np.random.Generator(np.random.PCG64(seeds[0]))
    cells={}
    for role in ("query","key"):
        zero,duplicated=0,0
        for _ in (0,1):
            x=rng.integers(-8,9,size=(spec.vertices,spec.half))
            zero+=int(np.all(x==0,axis=1).sum())
            duplicated+=len(x)-len(np.unique(x,axis=0))
        cells[role]={"zero":zero,"duplicate_appearances":duplicated}
    require=design.require
    require(any(x["zero"] or x["duplicate_appearances"] for x in cells.values()),"E423 registered toy no longer exact")
    write(path,{"study":STUDY,"scope":"toy","fixed_seed":seeds[0],"source_failure_counts":cells,
                "any_toy_teacher_training_or_evaluation_performed":False,"no_seed_substituted":True,
                "counterexample":directional.counterexample()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","fit","toy-source-stop"))
    p.add_argument("--toy",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--source-pin")
    p.add_argument("--timing",type=Path)
    a=p.parse_args()
    if a.mode=="freeze":
        _,r,t=freeze(a.toy)
        write(a.output,r)
        if a.timing is not None:
            write(a.timing,{"study":STUDY,"selection_sha256":digest(a.output),"integer_matrix_checks_per_seed":t,
                            "only_decomposition_wall_clock":True})
    elif a.mode=="fit":
        fit(a)
    else:
        failed_toy_receipt(a.output)


if __name__=="__main__":
    main()
