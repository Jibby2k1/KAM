"""Norm and chord matched cloned intervention on the auxiliary output head."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from math import sqrt
from pathlib import Path
from statistics import mean
from random import Random
import sys
from time import perf_counter


HERE=Path(__file__).resolve().parent
STUDY="kam-e397-auxiliary-head-centering-v1"
E386="aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
E393="6c1ed4ad3896616ed80a994b37d2e62596089ddd97efb63c2359f0940e7dd380"
SOURCE_PINS={"K4-adaptive":"040cfa5ab1ed4c182646ca0c5c129a038ce08f1e7b45410171a7071ab72b2759",
             "T1-adaptive":"436dd1154f687edfcc3e1bbf6ae541e1ee188af4552712c8a94aaebc7baaadc8"}
SEEDS=(397013,397033,397051,397069,397081)
PROBE=397173
WARM,SAMPLES,BOOT=24,8,4096
ARMS=("stock","centered","sham")


def check(condition,error):
    if not condition:
        raise ValueError(error)


def split_joint(torch, h, entries):
    average=h.mean(0)
    centered=h-average
    original=tuple(v.T@h for v in entries)
    common=tuple(v.sum(0)[:,None]*average for v in entries)
    variable=tuple(v.T@centered for v in entries)
    return original,common,variable


def cos(left,right):
    denominator=float(left.norm()*right.norm())
    return None if denominator<=1e-24 else float(left.flatten().dot(right.flatten()))/denominator


def choose(torch, base, centered, seed):
    native=float(base.norm())
    alternative=float(centered.norm())
    if min(native,alternative)<=1e-12:
        return "zero-vector",None
    gain=native/alternative
    if not .25<=gain<=4.:
        return "scale-cap",None
    a,b=base.flatten()/native,centered.flatten()/alternative
    cosine=float(a.dot(b))
    if cosine>.98:
        return "small-edit",None
    e=b-cosine*a
    if (length:=float(e.norm()))<=1e-12:
        return "no-sham-direction",None
    v=e/length
    rng=torch.Generator(device=base.device).manual_seed(seed)
    q=torch.randn(a.shape,device=base.device,dtype=a.dtype,generator=rng)
    q=q-float(q.dot(a))*a-float(q.dot(v))*v
    if (length:=float(q.norm()))<=1e-12:
        return "no-sham-direction",None
    d=native*(cosine*a+sqrt(max(0.,1.-cosine*cosine))*(q/length))
    selected=(gain*centered,d.reshape_as(base))
    check(all(torch.isfinite(item).all().item() for item in selected),"nonfinite head correction")
    check(abs(float((selected[0]-base).norm())-float((selected[1]-base).norm()))<=1e-9*native,
          "sham and correction chords differ")
    return "qualified",selected


def backward(torch, model, optimizer, batch, context, prior, ops):
    optimizer.zero_grad(set_to_none=True)
    cache=[]
    handle=model.encoder.lm_head.register_forward_pre_hook(
        lambda _module, inputs: cache.append(inputs[0][:,-1,:].detach()))
    try:
        raw, feature, pred=prior.feature_triplet(model,batch[0],batch[1],context.adaptive)
    finally:
        handle.remove()
    check(len(cache)==1 and cache[0].shape[0]==raw.numel()//4,"head input shape changed")
    causal=(pred-batch[1]).square().mean()
    native,direction,_,by_factor=ops.raw_vjps(raw,feature,batch[2])
    weight=model.encoder.lm_head.weight
    gradients=(direction,*by_factor)
    hidden=cache[0].double()
    direct,common,centered=split_joint(torch,hidden,[d.reshape(-1,4).double() for d in gradients])
    inherited=torch.autograd.grad(native,weight,retain_graph=True,create_graph=False)[0].double()
    scale=1e-10+2e-4*float(inherited.norm())
    check(float((inherited-direct[0]).norm())<=scale and
          all(float((u-v-w).norm())<=1e-10+2e-6*(float(u.norm())+float(v.norm())+float(w.norm()))
              for u,v,w in zip(direct,common,centered,strict=True)), "auxiliary head split does not reconstruct")
    check(all(p.grad is None for p in model.parameters()),"observation touched incoming gradients")
    full=causal+.25*native
    full.backward()
    return inherited,centered[0],(cos(*direct[1:]),cos(*common[1:]),cos(*centered[1:])),float(common[0].norm())/max(1e-12,float(inherited.norm())),full.detach()


def boot(rows):
    if min(map(len,rows.values()))<2 or sum(map(len,rows.values()))<12:
        return {"passes_eligibility":False,"passes_mechanism":False}
    related={}
    for seed,records in rows.items():
        related[seed]=[(int(r["centered"][0]<0 and r["centered"][1]<0)-int(r["sham"][0]<0 and r["sham"][1]<0),
                        r["centered"][2]-r["stock"][2]) for r in records]
    point=tuple(mean(mean(row[i] for row in values) for values in related.values()) for i in (0,1))
    rng=Random(397271)
    distribution=[[],[]]
    for _ in range(BOOT):
        sample=[[rng.choice(rows) for _ in rows] for rows in related.values()]
        for i,receiver in enumerate(distribution):
            receiver.append(mean(mean(row[i] for row in values) for values in sample))
    for col in distribution:
        col.sort()
    def quantile(col,p):
        rank=p*(len(col)-1)
        i=int(rank)
        return col[i]+(rank-i)*(col[min(i+1,len(col)-1)]-col[i])
    lower=quantile(distribution[0],.025)
    upper=quantile(distribution[0],.975)
    harm=quantile(distribution[1],.95)
    good=sum(mean(row[0] for row in values)>0 for values in related.values())
    return {"passes_eligibility":True,"paired_both_factor_gain_vs_sham":point[0],"paired_95_interval":[lower,upper],
            "favorable_seeds":good,"mean_causal_nMSE_harm":point[1],"one_sided_95_harm_upper":harm,
            "passes_mechanism":point[0]>=.1 and lower>0 and good>=4 and harm<=.0002}


def fork(args, torch, inherited):
    now=perf_counter()
    prior,parent,source,c,runtime,ops,exact_opt=inherited.inherit(args)
    from source_e340 import all_seed_values

    before=parent.read(args.e393_safe,SOURCE_PINS[args.arch])
    check(before["stage_sha256"]==E393 and before["architecture"]==args.arch and before["runtime"]==runtime and
          all(t["head_dominant_opposed_count"]==5 for t in before["by_age"]["0"]),"diagnostic parent differs")
    seed_roles=set(SEEDS)|{s+1000 for s in SEEDS}|{s+2000 for s in SEEDS}|{PROBE}
    check(len(seed_roles)==16 and seed_roles.isdisjoint(
        all_seed_values([c.lock,c.inherited,c.model_plan])|set(inherited.SEEDS)|{inherited.FRESH_SEED}|
        {e+o for e in (393017,393029,393041,393053,393061) for o in (0,1000,2000,3000)}),
        "new route seed roles overlap")
    probe,seal,ids=prior.make_batches(c,PROBE,"kam-e397-held-fixture-v1",0,12)
    seen=set(ids)
    counter={}
    summaries={}
    diagnostics=[]
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS:
        train,_train_seal,credit=prior.make_batches(c,seed+1000,"kam-e397-native-warm-and-current-v1",WARM,SAMPLES)
        check(len(credit)==12*(WARM+SAMPLES) and seen.isdisjoint(credit),"new carrier overlap")
        seen.update(credit)
        anchor=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
        anchor_opt=c.prior.optimize(c.model_plan,anchor,"cuda")
        for batch in train[:WARM]:
            prior.same_step(anchor,anchor_opt,c,"native",batch,ops)
        terms=Counter()
        records=[]
        for index,batch in enumerate(train[WARM:]):
            inherited.check_envelope(c,now)
            copy,copy_opt=prior.cloned(anchor,c,args.arch,anchor_opt)
            native,candidate,angles,mass,loss=backward(torch,copy,copy_opt,batch,c,prior,ops)
            plan,arms=choose(torch,native,candidate,(seed+2000)*20+index)
            terms[plan]+=1
            diagnostics.append((angles,mass))
            if arms:
                initial=inherited.fresh_readout(torch,prior,anchor,probe,c)
                alternatives=[prior.cloned(anchor,c,args.arch,anchor_opt) for _ in range(2)]
            prior.same_step(anchor,anchor_opt,c,"native",batch,ops)
            copy_opt.step()
            exact_opt(anchor,anchor_opt,copy,copy_opt,c.prior)
            if not arms:
                continue
            changes={ARMS[0]:[v-b for v,b in zip(inherited.fresh_readout(torch,prior,copy,probe,c),initial,strict=True)]}
            stored=[]
            for mode,(branch,optimizer),target in zip(ARMS[1:],alternatives,arms,strict=True):
                reference,_,_,_,exact_loss=backward(torch,branch,optimizer,batch,c,prior,ops)
                check(ops.exact(reference,native) and ops.exact(exact_loss,loss),"cloned input gradient/loss changed")
                for other,stock_param in zip(branch.parameters(),copy.parameters(),strict=True):
                    check((other.grad is stock_param.grad is None) or
                          (other.grad is not None and stock_param.grad is not None and
                           ops.exact(other.grad,stock_param.grad)), "cloned pre-edit gradient differs")
                head=branch.encoder.lm_head.weight
                gradient=head.grad.detach().clone()
                shift=.25*(target-native)
                head.grad.copy_((gradient.double()+shift).float())
                stored.append((head.grad.double()-gradient.double())*4.+native)
                optimizer.step()
                changes[mode]=[v-b for v,b in zip(inherited.fresh_readout(torch,prior,branch,probe,c),initial,strict=True)]
            base_len=float(native.norm())
            norms=[float(v.norm()) for v in stored]
            chords=[float((v-native).norm()) for v in stored]
            check(max(abs(z-base_len) for z in norms)<=.003*base_len and
                  abs(chords[0]-chords[1])<=.003*base_len,"rounded head norm/chord gate failed")
            records.append(changes)
        check(sum(terms.values())==SAMPLES,"missing sampled state")
        counter[str(seed)]=dict(terms)
        summaries[str(seed)]=records
    angles={path:[a[0][i] for a in diagnostics if a[0][i] is not None]
            for i,path in enumerate(("native-head","common-component","centered-component"))}
    all_records=[r for group in summaries.values() for r in group]
    return parent.write(args.output,{"study":STUDY,"stage_sha256":args.stage_sha256,
             "prospect_sha256":inherited.sha(HERE/"PROSPECTIVE_E397.md"),"architecture":args.arch,
             "runtime":runtime,"E393_source_sha256":SOURCE_PINS[args.arch],"fully_exact_stock_clones":len(diagnostics),
             "eligibility_by_seed":counter,"held_generated_episodes":144,"held_tape_sha256":seal["x_sha256"],
             "head_pair_geometry":{k:{"mean_cosine":mean(v) if v else None,"observations":len(v),
                                     "at_most_minus_095":sum(x<=-.95 for x in v)} for k,v in angles.items()},
             "mean_relative_native_common_gradient_norm":mean(v for _,v in diagnostics),
             "all_qualified_fresh_average_changes":{arm:[mean(row[arm][i] for row in all_records)
                for i in range(3)] if all_records else None for arm in ARMS},
             "decision":boot(summaries),"application_s":perf_counter()-now,
             "memory":c.prior.memory("cuda"),"no_native_or_prior_held_source":True})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("e386-stage","e374-stage","e374-canary","e376-safe","e360-stage","e349-stage","e340-stage",
                "e337-stage","e337-safe","canary","prepared","e393-safe","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",choices=("K4-adaptive","T1-adaptive"),required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.e386_stage.resolve()))
    inherited=import_module("run_e386")
    check(Path(inherited.__file__).resolve()==args.e386_stage.resolve()/"run_e386.py","scope module shadowed")
    inherited.pins(args.e386_stage,"E386_STAGE.sha256",E386)
    inherited.pins(HERE,"E397_STAGE.sha256",args.stage_sha256)
    import torch

    print(fork(args,torch,inherited))
