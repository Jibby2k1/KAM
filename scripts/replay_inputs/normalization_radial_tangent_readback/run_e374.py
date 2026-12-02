"""Generated counterfactual AdamW steps sharing one exact native state."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import torch

from radial_e374 import ARMS, compose, need, read_motion


E360_STAGE="57d651529f03fca48a11b70ed8bbfff0ceeb12fc9a1b1ed08a8c36ecc8dbc7b5"
STUDY="kam-e374-cloned-step-normalization-radial-v1"
TAPE_SEED=374121
PROBE_SEED=374137
INIT_SEED=374149
WARM,SAMPLES,PROBE_UPDATES=12,8,12


def decoder_context(args):
    stage=args.e360_stage.resolve()
    manifest=stage/"E360_STAGE.sha256"
    need(sha256(manifest.read_bytes()).hexdigest()==E360_STAGE,"frozen_E360_stage_pin_changed")
    for line in manifest.read_text().splitlines():
        pin,filename=line.split(maxsplit=1)
        candidate=stage/filename
        need(candidate.resolve().parent==stage and sha256(candidate.read_bytes()).hexdigest()==pin,
             "frozen_E360_module_changed")
    sys.path.insert(0,str(stage))
    run=import_module("run_e360")
    raw=import_module("step_e360")
    need(Path(run.__file__).resolve()==stage/"run_e360.py" and
         Path(raw.__file__).resolve()==stage/"step_e360.py","stock_auxiliary_module_shadowed")
    return (*run.context(args),raw)


def make_batches(context,seed,domain,warm,timed):
    from source_e340 import all_seed_values
    from step_e340 import build_generated_tapes
    reserved=all_seed_values([context.lock,context.inherited,context.model_plan])|{360139,360151}
    need(not reserved.intersection({TAPE_SEED,PROBE_SEED,INIT_SEED}),"registered_E374_rng_overlap")
    adm=dict(context.lock["admission"],canary_warm_updates=warm,canary_timed_updates=timed)
    plan=dict(context.lock,generated_canary_seed=seed,source_domain=domain,admission=adm)
    tape=build_generated_tapes(context.source,context.adaptive,context.inherited,context.geometric,
                               plan,"generated_canary",seed)
    cpu=tuple(tape.fields()[:3])
    identities={sha256(episode.contiguous().numpy().tobytes()).digest() for episode in cpu[0]}
    fields=tuple(item.to("cuda") for item in cpu)
    size=context.lock["batch_episodes"]
    need(len(fields[0])==size*(warm+timed),"generated_E374_role_mismatch")
    return [tuple(x[i:i+size] for x in fields) for i in range(0,len(fields[0]),size)],tape.receipt,identities


def feature_triplet(model,x,y,adaptive):
    raw=model.encoder(x.flatten(0,1))[:,-1].reshape(*x.shape[:-1],4)
    feature=adaptive.normalize(raw)*(x[...,4:8]!=6).any(-1,keepdim=True)
    pred,info=adaptive.batch_solve(feature,y,model.prior,adaptive.RIDGE)
    need(not bool(info.ne(0).any()) and torch.isfinite(raw).all().item() and
         pred.dtype==feature.dtype==torch.float32,"invalid_E374_original_feature_or_causal_solver")
    return raw,feature,pred


def same_step(model,optimizer,context,arm,minibatch,prior_ops):
    x,y,t=minibatch
    optimizer.zero_grad(set_to_none=True)
    raw,feature,pred=feature_triplet(model,x,y,context.adaptive)
    scalar=(pred-y).square().mean()
    native,direction,cross,_=prior_ops.raw_vjps(raw,feature,t)
    params=tuple(p for p in model.encoder.parameters() if p.requires_grad)
    native_vector=prior_ops.vector(native,params)
    pullback=lambda proposal: prior_ops.vector(raw,params,proposal)
    native_norm=float(native_vector.norm())
    need(float((native_vector-pullback(direction)).norm())<=1e-12+2e-5*native_norm,
         "native_full_raw_pullback_changed")
    edit=compose(raw,direction,cross,native_norm,pullback)
    loss=native if arm=="native" else prior_ops.surrogate(native,raw,edit.raw_by_arm[arm])
    full=scalar+.25*loss
    need(prior_ops.exact(native,loss) and prior_ops.exact(full,scalar+.25*native),
         "altered_E374_forward_loss_bits")
    pgrad,=torch.autograd.grad(loss,(model.prior,),retain_graph=True,allow_unused=True)
    need(pgrad is None and all(p.grad is None for p in model.parameters()),"offpath_state_or_prior_differs")
    full.backward()
    optimizer.step()
    return (raw.detach(),feature.detach(),pred.detach(),full.detach()),edit


@torch.no_grad()
def sweep(model,probe,context):
    triplets=[feature_triplet(model,x,y,context.adaptive) for x,y,_ in probe]
    return tuple(torch.cat(tensors) for tensors in zip(*triplets,strict=True))


def cloned(anchor,context,arch,optimizer):
    result=context.prior.model(context.model_plan,INIT_SEED,arch,"cuda").train()
    result.load_state_dict(anchor.state_dict(),strict=True)
    new=context.prior.optimize(context.model_plan,result,"cuda")
    new.load_state_dict(deepcopy(optimizer.state_dict()))
    return result,new


def overall(rows):
    return {name:{"min":min(r[name] for r in rows),"mean":mean(r[name] for r in rows),
                 "max":max(r[name] for r in rows)} for name in rows[0]}


def generate(args):
    start=perf_counter()
    earlier,parent,source,balance,context,_,runtime,ops=decoder_context(args)
    data,data_seal,data_ids=make_batches(context,TAPE_SEED,"kam-e374-current-steps-v1",WARM,SAMPLES)
    probe,probe_seal,probe_ids=make_batches(context,PROBE_SEED,"kam-e374-independent-probes-v1",0,PROBE_UPDATES)
    target=torch.cat([y for _,y,_ in probe])
    need(data_seal["x_sha256"]!=probe_seal["x_sha256"] and data_ids.isdisjoint(probe_ids),
         "new_probe_carrier_commitment_overlap")
    torch.cuda.reset_peak_memory_stats()
    reports={}
    for arch in context.lock["architectures"]:
        seed=INIT_SEED
        anchor=context.prior.model(context.model_plan,seed,arch,"cuda").train()
        opt=context.prior.optimize(context.model_plan,anchor,"cuda")
        counters=balance.CounterAudit()
        for batch in data[:WARM]:
            source.train_step(anchor,context.reader.predictor,opt,batch,context.adaptive,"native_teacher",
                              context.lock,counters)
        outcomes=defaultdict(list)
        checks=[]
        active=0
        for batch in data[WARM:]:
            prior=sweep(anchor,probe,context)
            with torch.no_grad():
                original=feature_triplet(anchor,*batch[:2],context.adaptive)
                changed=batch[1].clone()
                changed[:,2]+=16.
                altered=feature_triplet(anchor,batch[0],changed,context.adaptive)
                need(ops.exact(original[1],altered[1]) and ops.exact(original[2][:,:3],altered[2][:,:3]),
                     "observed_current_or_future_label_leak")
            native_pair,native_obj=None,None
            digest=context.prior.weight_pin(anchor)
            audit=None
            for arm in ARMS:
                copy,schedule=cloned(anchor,context,arch,opt)
                need(context.prior.weight_pin(copy)==digest,"pre_update_clone_differs")
                values,edit=same_step(copy,schedule,context,arm,batch,ops)
                need(all(ops.exact(a,b) for a,b in zip(original,values[:3],strict=True)),
                     "offpath_forward_feature_or_prediction_changes")
                if arm=="native":
                    native_pair=(copy,schedule)
                    native_obj=values[-1]
                    audit=edit
                    active+=int(edit.edit_active)
                else:
                    need(ops.exact(native_obj,values[-1]) and edit.updated_norms==audit.updated_norms
                         and edit.cross_norms==audit.cross_norms and edit.scale==audit.scale and
                         all(ops.exact(edit.raw_by_arm[name],audit.raw_by_arm[name]) for name in ARMS),
                         "same_state_gradient_selection_differs")
                later=sweep(copy,probe,context)
                r0,h0,p0=prior
                r1,h1,p1=later
                outcomes[arm].append({**read_motion(r0,h0,p0,r1,h1,p1,target),
                                      "actual_aux_encoder_norm":edit.updated_norms[arm]})
            need(context.prior.weight_pin(anchor)==digest,"non_native_clone_mutated_anchor")
            stock=source.train_step(anchor,context.reader.predictor,opt,batch,context.adaptive,
                                    "native_teacher",context.lock,counters)
            need(ops.exact(stock.loss,native_obj),"native_cloned_criterion_differs")
            earlier.exact_opt(anchor,opt,*native_pair,context.prior)
            checks.append({"strength":audit.strength,"original_E363_strength":audit.original_E363_strength,
                           "scale":audit.scale,"stock_norm":audit.stock_norm,**audit.component_audit})
            parent.time_guard(context,start,"cuda")
        contrasts={}
        for left,right in (("radial_decrease","scale_only"),("full_decrease","tangent_decrease"),
                           ("tangent_decrease","scale_only"),("full_decrease","native")):
            pairs=[{name:a[name]-b[name] for name in a} for a,b in zip(outcomes[left],outcomes[right],strict=True)]
            contrasts[f"{left}_minus_{right}"]=overall(pairs)
        reports[arch]={"common_edit_active_steps":active,"native_optimizer_state_exact_steps":SAMPLES,
                       "per_step_audit":overall(checks),"lane_readback":{key:overall(h) for key,h in outcomes.items()},
                       "same_state_paired_deltas":contrasts,"passes":active>=2}
    peak=context.prior.memory("cuda")
    need(0<peak["allocated_bytes"]<=peak["reserved_bytes"]<=4*1024**3,"generated_E374_memory_outside_scope")
    passed=all(row["passes"] for row in reports.values())
    receipt=parent.write(args.output,{"study":STUDY,"generated_only":True,
        "protocol_sha256":sha256(Path(__file__).with_name("PROSPECTIVE_E374.md").read_bytes()).hexdigest(),
        "E360_stage_sha256":E360_STAGE,"passes":passed,"runtime":runtime,
        "reported_cohort_is_independent_generated_no_parent_fit_opened":True,"by_architecture":reports,
        "source_commitments":{"current":data_seal,"probe":probe_seal,"exact_input_episode_overlap":0},
        "peak":peak,"wall_s":perf_counter()-start})
    print(receipt)
    return passed


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for field in ("e360-stage","e349-stage","e340-stage","e337-stage","e337-safe","canary","prepared","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    raise SystemExit(0 if generate(parser.parse_args()) else 2)
