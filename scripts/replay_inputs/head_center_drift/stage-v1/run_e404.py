"""Exact fixed-state mean-shift analysis at matched training ages."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE=Path(__file__).resolve().parent
STUDY="kam-e404-read-head-mean-drift-v1"
E400_STAGE="4b10794a7c3d0e8cbbbc2f123c58c5b66f38a23cd6fd87e738b160b6e35cea72"
E386_STAGE="aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
E400_TERMINALS={"K4-adaptive":"d2f3e1657fc6d15201b9fd6801943a2866a1d344951dd2640f1dcc30d486d711",
                "T1-adaptive":"66d920a577b17407e1d2520538b897f4dd39c6b4b93a197f651af5101f92ef42"}
FRESH=(404011,404029,404047,404063,404077)
AGES=(0,1,4,12,24,48,96,192)
LATE=(24,48,96,192)
ROWS=("fixed","independent","test-mean","norm-placebo")


def check(condition,message):
    if not condition:
        raise ValueError(message)


def inner(one,two):
    one,two=one.flatten(),two.flatten()
    denom=float(one.norm()*two.norm())
    return None if denom<=1e-24 else max(-1.,min(1.,float(one.dot(two))/denom))


def weights(h, vectors, offset):
    adjusted=h-offset
    return tuple(part.T@adjusted for part in vectors)


def quantify(torch, model, test, mu, estimate, placebo, prior, context, ops):
    snapshot=tuple((p._version,p.grad.detach().clone() if p.grad is not None else None) for p in model.parameters())
    captured=[]
    hook=model.encoder.lm_head.register_forward_pre_hook(lambda _m,inputs:captured.append(inputs[0][:,-1,:].detach()))
    try:
        raw,feature,_=prior.feature_triplet(model,test[0],test[1],context.adaptive)
    finally:
        hook.remove()
    check(len(captured)==1,"unexpected linear head use")
    h=captured[0].double()
    vectors=tuple(v.detach().reshape(-1,4).double() for v in ops.raw_vjps(raw,feature,test[2])[3])
    test_mean=h.mean(0)
    offsets=(mu,estimate,test_mean,placebo)
    observations={name:weights(h,vectors,center) for name,center in zip(ROWS,offsets,strict=True)}
    actual=tuple(ops.vector(raw,(model.encoder.lm_head.weight,),v) for v in ops.raw_vjps(raw,feature,test[2])[3])
    for i in range(2):
        anchored=observations["fixed"][i]
        exact=actual[i].reshape_as(anchored)
        centered=observations["test-mean"][i]
        mean_drift=vectors[i].sum(0)[:,None]*(test_mean-mu)
        center_error=anchored-centered-mean_drift
        check(float((anchored-exact).norm())<=1e-10+2e-4*float(exact.norm()) and
              float(center_error.norm())<=1e-10+1e-8*(float(anchored.norm())+float(centered.norm())+float(mean_drift.norm())),
              "fixed-state gradient identity changed")
    check(ops.same_persistent_gradient(tuple(model.parameters()),snapshot),"probe wrote model gradient state")
    return {"cosines":{k:inner(*v) for k,v in observations.items()},
            "norms":{k:[float(p.norm()) for p in r] for k,r in observations.items()},
            "reference_to_test_mu":float((test_mean-mu).norm()),
            "refer_to_estimated_mu":float((estimate-mu).norm()),
            "estimated_to_test_mu":float((estimate-test_mean).norm())}


def reduce(data):
    pair={}
    for age in AGES:
        rows=data[age]
        pair[str(age)]={"cases":len(rows),
            "cosines":{k:{"mean":mean(available) if (available := [r["cosines"][k] for r in rows if r["cosines"][k] is not None]) else None,
                          "negative_at_most_095":sum(r["cosines"][k] is not None and r["cosines"][k]<=-.95 for r in rows),
                          "abs_below_08":sum(r["cosines"][k] is not None and abs(r["cosines"][k])<.8 for r in rows)}
                       for k in ROWS},
            "mean_drift":{k:mean(r[k] for r in rows) for k in
             ("reference_to_test_mu","refer_to_estimated_mu","estimated_to_test_mu")},
            "mean_factor_norms":{k:[mean(r["norms"][k][i] for r in rows) for i in (0,1)] for k in ROWS}}
    eligible=[r for age in LATE for r in data[age] if r["cosines"]["fixed"] is not None and r["cosines"]["fixed"]<=-.95]
    release={key:sum(r["cosines"][key] is not None and abs(r["cosines"][key])<.8 for r in eligible)
             for key in ROWS[1:]}
    n=len(eligible)
    return {"by_age":pair,"late_eligible":n,"late_release_counts":release,"passes_drift_diagnosis":
            n>=12 and 4*release["independent"]>=3*n
            and 10*(release["independent"]-release["norm-placebo"])>=3*n}


def run(args, torch, inherited, e400):
    now=perf_counter()
    prior,parent,_source,c,runtime,ops,_=inherited.inherit(args)
    old=parent.read(args.e400_terminal,E400_TERMINALS[args.arch])
    check(old["stage_sha256"]==E400_STAGE and old["runtime"]==runtime and old["initial_forward_bitwise_equal"]
         and old["architecture"]==args.arch and not old["passes_both_controls"],"E400 physical antecedent differs")
    locked={v["seed"]:v for v in old["receipts_by_seed"]}
    from source_e340 import all_seed_values

    fresh_seeds={seed+offset for seed in FRESH for offset in (0,1000,2000,4000)}
    analysis_seeds={seed+offset for seed in (*e400.SEEDS,*FRESH) for offset in (5000,6000,7000)}
    external=all_seed_values([c.lock,c.inherited,c.model_plan])|{s+offset for s in e400.SEEDS for offset in (0,1000,2000,3000,4000)}
    check(len(fresh_seeds)==len(FRESH)*4 and len(analysis_seeds)==30 and not(
          external&(fresh_seeds|analysis_seeds) or fresh_seeds&analysis_seeds),"E404 RNG namespaces overlap")
    torch.cuda.reset_peak_memory_stats()
    seen=set()
    report={}
    for name,seeds in (("exact-parent-training",e400.SEEDS),("fresh-training",FRESH)):
        age_data={age:[] for age in AGES}
        for seed in seeds:
            cal_domain="kam-e400-calibration-v1" if seed in locked else "kam-e404-calibration-v1"
            train_domain="kam-e400-train-v1" if seed in locked else "kam-e404-train-v1"
            calc,cs,cal_ids=prior.make_batches(c,seed+1000,cal_domain,0,e400.CAL)
            train,ts,train_ids=prior.make_batches(c,seed+2000,train_domain,0,e400.UPDATES)
            estimates,_es,est_ids=prior.make_batches(c,seed+5000,"kam-e404-estimate-hidden-means-v1",0,len(AGES))
            tests,_qs,test_ids=prior.make_batches(c,seed+6000,"kam-e404-factor-drift-probe-v1",0,len(AGES))
            for item,n in ((cal_ids,e400.CAL),(train_ids,e400.UPDATES),(est_ids,len(AGES)),(test_ids,len(AGES))):
                check(len(item)==12*n and seen.isdisjoint(item),"reused episode input role")
                seen.update(item)
            if seed in locked:
                check(cs["x_sha256"]==locked[seed]["calibration_source"] and ts["x_sha256"]==locked[seed]["training_source"],
                      "E400 source replay mismatch")
            model=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
            reference,initial=e400.calibration_mean(torch,model,calc)
            mu=reference.float()
            model.encoder.lm_head=e400.affine(torch,model.encoder.lm_head,mu)
            check(all(ops.exact(x,y) for x,y in zip(initial,e400.read_calibration(torch,model,calc),strict=True)),
                  "initial affine relative logits not exact")
            opt=c.prior.optimize(c.model_plan,model,"cuda")
            if seed in locked:
                old_ages=next(row for row in locked[seed]["branches"] if row["arm"]=="mean-centered")["calibration_age_observations"]
            for age in range(e400.UPDATES+1):
                inherited.check_envelope(c,now)
                if seed in locked and str(age) in old_ages:
                    prior_value=old_ages[str(age)]
                    actual=e400.objective(torch,prior,model,calc[0],c,ops)
                    check(max(abs(a-b) for a,b in zip((*actual[0],actual[1]),
                          (*prior_value[0],prior_value[1]),strict=True))<=1e-6,"E400 monitored trajectory not recovered")
                if age in AGES:
                    index=AGES.index(age)
                    current,_=e400.calibration_mean(torch,model,[estimates[index]])
                    cursor=current-mu.double()
                    placebo=mu.double()+(e400.centered_offset(torch,cursor,(seed+7000)*20+index).double()
                                        if float(cursor.norm())>1e-12 else cursor)
                    age_data[age].append(quantify(torch,model,tests[index],mu.double(),current,placebo,prior,c,ops))
                if age<e400.UPDATES:
                    prior.same_step(model,opt,c,"native",train[age],ops)
        check(all(len(item)==5 for item in age_data.values()),"E404 matched state count differs")
        report[name]=reduce(age_data)
    return parent.write(args.output,{"study":STUDY,"stage_sha256":args.stage_sha256,
                "E400_terminal_sha256":E400_TERMINALS[args.arch],"architecture":args.arch,"runtime":runtime,
                "reports":report,"E400_calibration_trajectory_replays_verified":20,
                "no_probe_changed_weights_gradients_optimizer_or_logits":True,"native_or_prior_held_opened":False,
                "application_s":perf_counter()-now,"memory":c.prior.memory("cuda")})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("e400-stage","e400-terminal","e386-stage","e374-stage","e374-canary","e376-safe","e360-stage","e349-stage",
                "e340-stage","e337-stage","e337-safe","canary","prepared","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",choices=("K4-adaptive","T1-adaptive"),required=True)
    args=parser.parse_args()
    scope=args.e386_stage.resolve()
    sys.path.insert(0,str(scope))
    inherited=import_module("run_e386")
    check(Path(inherited.__file__).resolve()==scope/"run_e386.py","pinned parent module shadowed")
    inherited.pins(scope,"E386_STAGE.sha256",E386_STAGE)
    source=inherited.pins(args.e400_stage,"E400_STAGE.sha256",E400_STAGE)
    inherited.pins(HERE,"E404_STAGE.sha256",args.stage_sha256)
    sys.path.insert(0,str(source))
    e400=import_module("run_e400")
    check(Path(e400.__file__).resolve()==source/"run_e400.py","pinned E400 module shadowed")
    import torch

    print(run(args,torch,inherited,e400))
