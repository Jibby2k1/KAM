"""Measure when the factor-gradient pullback loses angular separation."""
from argparse import ArgumentParser
from collections import defaultdict
from importlib import import_module
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
STUDY = "kam-e393-restricted-pullback-spectrum-v1"
PARENT = "aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
SOURCE_E391 = "aa2e6d93613f633083bde9d5fca258325c9e962f7ca38f0aa89e492c096bfc40"
E391_TERMINALS = {"K4-adaptive": "98c057cb8bb1c4d1ffaaafbf2e8e64874c6db919cb1391b949fcd6e74090b4b6",
                   "T1-adaptive": "123cc905db54c6ad81a3de1e49af9b37b97d72fa09bdf023c281e7b332f078f6"}
SEEDS = (393017, 393029, 393041, 393053, 393061)
AGES = (0, 1, 4, 12, 24, 48, 96)
GROUPS = ("full", "head", "nonhead", "core", "memory", "residual")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(one, two):
    a,b,inner=(float(one.dot(one)),float(two.dot(two)),float(one.dot(two)))
    require(all(isfinite(v) for v in (a,b,inner)) and min(a,b)>=0., "invalid Gram")
    cosine = (inner/sqrt(a*b)) if min(a,b)>1e-24 else None
    require(cosine is None or abs(cosine)<=1.+1e-9, "cosine numerical bound missed")
    return (a,b,inner), None if cosine is None else min(1.,max(-1.,cosine))


def singular_ratio(raw, full):
    norms=tuple(float(v.norm()) for v in raw)
    _,c=geometry(*raw)
    if c is None or abs(c)>=1.-1e-10:
        return None
    a=full[0]/norms[0]
    b=(full[1]/norms[1]-c*a)/sqrt(1.-c*c)
    (aa,bb,ab),_=geometry(a,b)
    total=aa+bb
    large=(total+sqrt((aa-bb)**2+4*ab**2))/2
    if large<=1e-24:
        return None
    residual=b-(ab/aa)*a if aa>1e-24 else b
    det=aa*float(residual.dot(residual))
    return sqrt(det)/large


def partitions(torch, named, device):
    sizes=defaultdict(list)
    offsets=0
    for name,p in named:
        size=p.numel()
        if name.startswith("lm_head."):
            label="head"
        elif name.startswith("blocks."):
            label="core"
        elif name.startswith("memory_layers."):
            label="memory"
        else:
            label="residual"
        sizes[label].extend(range(offsets, offsets+size))
        offsets+=size
    require(sizes["head"] and sizes["core"] and sizes["residual"], "missing registered parameter group")
    sizes["nonhead"]=sorted(sizes["core"]+sizes["memory"]+sizes["residual"])
    sizes["full"]=list(range(offsets))
    return {key:torch.tensor(sizes[key],dtype=torch.long,device=device) for key in GROUPS}


def preconditioner(torch, named, opt, age):
    require(len(opt.param_groups)==1, "optimizer parameter groups differ")
    group=opt.param_groups[0]
    beta,eps=group["betas"][1],group["eps"]
    if age == 0:
        require(not opt.state, "optimizer state at initialization")
        return torch.full((sum(p.numel() for _,p in named),),eps**(-.5),device=named[0][1].device,dtype=torch.float64)
    correction=1-beta**age
    parts=[]
    for _,param in named:
        state=opt.state.get(param)
        if state is None:
            parts.append(torch.full_like(param,eps**(-.5),dtype=torch.float64).flatten())
            continue
        step=float(state["step"])
        # A dormant parameter can have a shorter local clock.
        require(0<step<=age, "observed AdamW state clock differs")
        local=correction if step==age else 1-beta**step
        second=state["exp_avg_sq"].detach().double().flatten()
        require(bool((second>=0).all()), "invalid AdamW second moment")
        parts.append((torch.sqrt(second/local)+eps).rsqrt())
    return torch.cat(parts)


def evaluate(torch, model, batch, prior, oracle, source, context, ops, named, index, precond):
    params=tuple(p for _,p in named)
    direct=prior.offpath_gradients(torch, oracle, source, model, batch, context, params)
    x,y,target=batch
    raw, feature, _=oracle.feature_triplet(model,x,y,context.adaptive)
    _,_,_,raw_vectors=ops.raw_vjps(raw,feature,target)
    lifted=tuple(ops.vector(raw,params,v) for v in raw_vectors)
    require(all(float((a-b).norm()) <= 1e-10+2e-4*float(a.norm())
                for a,b in zip(direct,lifted,strict=True)),"factor pullback mismatch")
    raw_vectors=tuple(v.double().flatten() for v in raw_vectors)
    full_energy, _=geometry(*direct)
    require(min(full_energy[:2])>1e-24, "undefined full factor normalization")
    groups={}
    for name in GROUPS:
        positions=index[name]
        gram,angle=geometry(*(v.index_select(0,positions) for v in direct))
        groups[name]={
            "cosine":angle,
            "factor_energy_shares":[gram[i]/full_energy[i] for i in range(2)],
            "full_cosine_contribution":gram[2]/sqrt(full_energy[0]*full_energy[1]),
        }
    require(all(abs(sum(groups[g]["factor_energy_shares"][i] for g in ("head","core","memory","residual"))-1.)<=1e-8
                for i in range(2)) and abs(sum(groups[g]["full_cosine_contribution"] for g in ("head","core","memory","residual"))-
                                          groups["full"]["full_cosine_contribution"])<=1e-8,
            "partition excludes or duplicates gradients")
    return {"raw_cosine":geometry(*raw_vectors)[1], "encoder_cosine":groups["full"]["cosine"],
            "after_Adam_metric_cosine":geometry(*(v*precond for v in direct))[1],
            "restricted_singular_ratio":singular_ratio(raw_vectors,direct), "partitions":groups}


def summarize(rows):
    plain=("raw_cosine","encoder_cosine","after_Adam_metric_cosine","restricted_singular_ratio")
    result={k:{"defined":sum(row[k] is not None for row in rows),
               "values_min_mean_max":([min(values),mean(values),max(values)] if (values := [r[k] for r in rows if r[k] is not None]) else None)}
            for k in plain}
    result["encoder_opposed_count"]=sum(r["encoder_cosine"] is not None and r["encoder_cosine"]<=-.95 for r in rows)
    result["Adam_escapes_among_opposed_count"]=sum(r["encoder_cosine"] is not None and r["encoder_cosine"]<=-.95
                                                  and r["after_Adam_metric_cosine"] is not None
                                                  and r["after_Adam_metric_cosine"]>-.95 for r in rows)
    result["head_dominant_opposed_count"]=sum(r["encoder_cosine"] is not None and r["encoder_cosine"]<=-.95
            and (h:=r["partitions"]["head"])["cosine"] is not None and h["cosine"]<=-.95
            and min(h["factor_energy_shares"])>.70 for r in rows)
    result["partitions"]={}
    for label in GROUPS:
        buckets=[row["partitions"][label] for row in rows]
        result["partitions"][label]={
            "mean_cosine":mean(values) if (values := [p["cosine"] for p in buckets if p["cosine"] is not None]) else None,
            "average_factor_energy_shares":[mean(p["factor_energy_shares"][i] for p in buckets) for i in range(2)],
            "average_full_cosine_contribution":mean(p["full_cosine_contribution"] for p in buckets),
        }
    return result


def simulate(args, torch, prior):
    start=perf_counter()
    oracle,parent,source,c,runtime,ops,_=prior.inherit(args)
    observation=parent.read(args.e391_safe,E391_TERMINALS[args.arch])
    require(observation["source_stage_sha256"]==SOURCE_E391 and observation["architecture"]==args.arch and
            observation["runtime"]==runtime and observation["stock_clones_exact"]==80 and
            observation["cohorts"]["replication"]["raw_interior_and_encoder_excluded"]==35 and
            observation["cohorts"]["replication"]["tangent_encoder_interior_and_encoder_excluded"]==0,
            "precursor setup or qualification differs")
    from source_e340 import all_seed_values

    external=all_seed_values([c.lock,c.inherited,c.model_plan]) | set(prior.SEEDS) | {s+1000 for s in prior.SEEDS} | {
        prior.FRESH_SEED,391031,391047,391059,391063,391087,392031,392047,392059,392063,392087}
    role_seeds={s+offset for s in SEEDS for offset in (0,1000,2000,3000)}
    require(len(role_seeds)==4*len(SEEDS) and role_seeds.isdisjoint(external),"shared generated RNG role")
    seen=set()
    results={a:[[],[]] for a in AGES}
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS:
        specs=(("train",1000,96),("probe-a",2000,len(AGES)),("probe-b",3000,len(AGES)))
        prepared=[]
        for name,offset,count in specs:
            batches,_receipt,ids=oracle.make_batches(c,seed+offset,"kam-e393-"+name+"-generated-v1",0,count)
            require(len(ids)==12*count and ids.isdisjoint(seen),"exact generated input overlap")
            seen.update(ids)
            prepared.append(batches)
        train,probe_a,probe_b=prepared
        model=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
        opt=c.prior.optimize(c.model_plan,model,"cuda")
        named=tuple((key,p) for key,p in model.encoder.named_parameters() if p.requires_grad)
        index=partitions(torch,named,named[0][1].device)
        for age in range(AGES[-1]+1):
            prior.check_envelope(c,start)
            if age in results:
                i=AGES.index(age)
                all_params=tuple(model.parameters())
                weights=tuple((p._version, p.grad.detach().clone() if p.grad is not None else None) for p in all_params)
                opt_marks=tuple((tensor,tensor._version) for state in opt.state.values()
                                for tensor in state.values() if isinstance(tensor,torch.Tensor))
                metric=preconditioner(torch,named,opt,age)
                for j,probe in enumerate((probe_a[i],probe_b[i])):
                    results[age][j].append(evaluate(torch,model,probe,prior,oracle,source,c,ops,named,index,metric))
                require(ops.same_persistent_gradient(all_params,weights) and
                        all(t._version==version for t,version in opt_marks),"observation path changed training state")
            if age<AGES[-1]:
                oracle.same_step(model,opt,c,"native",train[age],ops)
    summary={str(age):[summarize(rows) for rows in results[age]] for age in AGES}
    return parent.write(args.output, {"study":STUDY,"stage_sha256":args.stage_sha256,"protocol_sha256":prior.sha(HERE/"PROSPECTIVE_E393.md"),
                        "E386_stage_sha256":PARENT,"E391_stage_sha256":SOURCE_E391,"architecture":args.arch,
                        "runtime":runtime,"probe_labels":["probe-a","probe-b"],"rows_per_age_per_probe":len(SEEDS),
                        "exact_input_distinct":True,"training_optimizer_modified_by_probe":False,
                        "seed_count":len(SEEDS),"ages":list(AGES),"by_age":summary,
                        "used_native_or_held_roles":False,"application_s":perf_counter()-start,"allocator":c.prior.memory("cuda")})


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("e386-stage","e374-stage","e374-canary","e376-safe","e360-stage","e349-stage","e340-stage",
                "e337-stage","e337-safe","canary","prepared","e391-safe","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",choices=("K4-adaptive","T1-adaptive"),required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.e386_stage.resolve()))
    prior=import_module("run_e386")
    require(Path(prior.__file__).resolve()==args.e386_stage.resolve()/"run_e386.py","parent module shadowed")
    prior.pins(args.e386_stage,"E386_STAGE.sha256",PARENT)
    prior.pins(HERE,"E393_STAGE.sha256",args.stage_sha256)
    import torch

    print(simulate(args,torch,prior))
