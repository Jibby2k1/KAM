"""Exact optimizer-state paired generated test of a projected encoder step."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

from geometry_e386 import chord_coordinates, multipliers


STUDY = "kam-e386-cloned-post-adam-constrained-step-v1"
E374_STAGE = "c5585ab247619a85afc4752d815af1c59e6a750ee399de0db51fc00b9ffe4d1f"
E374_CANARY = "090dcc3652198f116b293d98ce5e1d6ba9248db9a7215d1273a20fd5ba4eaa77"
E376_SAFE = "f6bde1cd24a914bfa22ee5fc07bbe21812e2e1d56672254966e39e1f94f4c3d3"
SEEDS = (386031,386047,386059,386063,386087)
WARM, SAMPLES, FRESH_BATCHES, FRESH_SEED = 24,8,12,386193
ARMS = ("stock", "projected", "norm_only", "chord_sham")
MAX_WALL, MAX_BYTES = 420,4*1024**3
HERE = Path(__file__).resolve().parent


def need(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def pins(root, name, expected):
    folder = root.resolve()
    manifest = folder/name
    need(sha(manifest)==expected,"E386 source commitment changed")
    for row in manifest.read_text().splitlines():
        digest,filename = row.split(maxsplit=1)
        item = folder/filename
        need(item.resolve().parent==folder and not item.is_symlink() and sha(item)==digest,
             "E386 source member changed")
    return folder


def inherit(args):
    stage = pins(args.e374_stage,"E374_STAGE.sha256",E374_STAGE)
    sys.path.insert(0,str(stage))
    operator=import_module("run_e374")
    need(Path(operator.__file__).resolve()==stage/"run_e374.py","E374 operator import shadowed")
    earlier, parent, source, policy, context, prepared, runtime, ops = operator.decoder_context(args)
    from replay_e349 import exact_opt

    vetted=parent.read(args.e374_canary,E374_CANARY)
    result=parent.read(args.e376_safe,E376_SAFE)
    need(vetted["runtime"]==runtime and vetted["generated_only"] and vetted["passes"]
         and result["both_architectures_reproduce_complete_decrease_harm"] is True
         and result["both_architectures_radial_explanation_passes"] is False
         and result["native_dataset_opened"] is result["prior_fitted_checkpoints_or_held_opened"] is False,
         "exact generated precursor gate failed")
    return operator, parent, source, context, runtime, ops, exact_opt


def flat(torch, params):
    return torch.cat([p.detach().double().reshape(-1) for p in params])


def copy_at_base(torch, params, base, delta):
    with torch.no_grad():
        end=base+delta
        offsets=0
        for p in params:
            n=p.numel()
            p.copy_(end[offsets:offsets+n].reshape(p.shape))
            offsets+=n
    need(offsets==end.numel(),"parameter target slice coverage differs")


def offpath_gradients(torch, operator, source, model, minibatch, context, params):
    x,y,t = minibatch
    state = tuple((p._version,p.grad.detach().clone() if p.grad is not None else None) for p in model.parameters())
    _, feature, prediction = operator.feature_triplet(model,x,y,context.adaptive)
    by_coordinate = (feature-t).square()
    first=by_coordinate[...,:2].sum(-1).mean()
    second=by_coordinate[...,2:].sum(-1).mean()
    gradient=tuple(source._vector(torch,obj,params) for obj in (first,second))
    need(all(old==p._version and (p.grad is None if prior is None else
             p.grad is not None and torch.equal(p.grad,prior))
             for p,(old,prior) in zip(model.parameters(),state,strict=True)),"E386 diagnostics wrote training state")
    return gradient


def fresh_readout(torch, operator, model, probe, context):
    g0,g1,sse,target_energy = [],[],[],[]
    with torch.no_grad():
        for x,y,t in probe:
            _,feature,pred=operator.feature_triplet(model,x,y,context.adaptive)
            error=(feature.double()-t.double()).square()
            g0.append(float(error[...,:2].sum(-1).mean()))
            g1.append(float(error[...,2:].sum(-1).mean()))
            sse.append(float((pred[:,-12:].double()-y[:,-12:].double()).square().sum()))
            target_energy.append(float(y[:,-12:].double().square().sum()))
    need(all(isfinite(z) for z in g0+g1+sse+target_energy) and sum(target_energy)>0,"invalid fresh prediction or factor readout")
    return (mean(g0),mean(g1),sum(sse)/sum(target_energy))


def finite_pairs(torch, gradients, d, seed):
    norms=[float(v.norm()) for v in gradients]
    length=float(d.norm())
    need(all(isfinite(z) for z in [*norms,length]),"nonfinite optimizer state")
    if min(*norms,length)<=1e-12:
        return "zero-direction",None
    g,h = (v/n for v,n in zip(gradients,norms,strict=True))
    correlation=float(g.dot(h))
    if abs(correlation)>=.95:
        return "cosine-outside-range",None
    margin=.025*length
    a,b=(float(v.dot(d))+margin for v in (g,h))
    one,two,branch=multipliers(a,b,correlation)
    if branch=="unchanged":
        return "stock-already-feasible",None
    projected=d-one*g-two*h
    norm=float(projected.norm())
    chord=float((projected-d).norm())
    if chord>.50*length:
        return "correction-over-half-step",None
    need(min(one,two)>=-1e-12 and max(float(g.dot(projected)),float(h.dot(projected)))
         <=-(.025-1e-8)*length,"theoretical point missed constraint boundary")
    para, perpendicular = chord_coordinates(length,norm,chord)
    orthonormal,_=torch.linalg.qr(torch.stack((d/length,g,h),dim=1),mode="reduced")
    rng=torch.Generator(device=d.device).manual_seed(seed)
    sample=torch.randn(d.shape,dtype=torch.float64,device=d.device,generator=rng)
    residual=sample-orthonormal@(orthonormal.T@sample)
    residual_norm=float(residual.norm())
    if not isfinite(residual_norm) or residual_norm<=1e-10:
        return "no-chord-sham-direction",None
    unit=residual/residual_norm
    need(max(abs(float(unit.dot(v))) for v in (d/length,g,h))<=1e-9,"chord control is not orthogonal")
    sham=(para/length)*d+perpendicular*unit
    return branch,(g,h,length,projected,(norm/length)*d,sham,correlation)


def check_envelope(context,start):
    need(perf_counter()-start<=MAX_WALL and max(context.prior.memory("cuda").values())<=MAX_BYTES,
         "registered E386 application or CUDA allocator cap")


def run(args, torch):
    start=perf_counter()
    pins(HERE,"E386_STAGE.sha256",args.stage_sha256)
    operator,parent,source,c,runtime,ops,exact_opt=inherit(args)
    arch=args.arch
    need(arch in c.lock["architectures"] and len(c.lock["architectures"])==2,"inherited two architecture identities changed")
    from source_e340 import all_seed_values
    reserved=all_seed_values([c.lock,c.inherited,c.model_plan])
    sequence=[(seed,seed+1000,seed+3000) for seed in SEEDS]
    own={FRESH_SEED}|{part for row in sequence for part in row}
    need(len(own)==1+3*len(SEEDS) and own.isdisjoint(reserved|{374121,374137,374149,360139,360151}),
         "E386 deliberate random scope overlaps")
    probe,probe_receipt,probe_ids=operator.make_batches(c,FRESH_SEED,"kam-e386-fresh-generated-v1",0,FRESH_BATCHES)
    seen=set(probe_ids)
    rows={}
    torch.cuda.reset_peak_memory_stats()
    for seed,tape_seed,sham_seed in sequence:
        train,train_receipt,identities=operator.make_batches(
            c,tape_seed,"kam-e386-current-update-tape-v1",WARM,SAMPLES)
        need(len(identities)==12*(WARM+SAMPLES) and identities.isdisjoint(seen),
             "E386 generated input roles reuse exact observations")
        seen.update(identities)
        anchor=c.prior.model(c.model_plan,seed,arch,"cuda").train()
        opt=c.prior.optimize(c.model_plan,anchor,"cuda")
        for batch in train[:WARM]:
            operator.same_step(anchor,opt,c,"native",batch,ops)
        record=[]
        eligibility=Counter()
        for index,batch in enumerate(train[WARM:]):
            check_envelope(c,start)
            params=tuple(p for p in anchor.encoder.parameters() if p.requires_grad)
            base=flat(torch,params)
            prior_before=fresh_readout(torch,operator,anchor,probe,c)
            gradients=offpath_gradients(torch,operator,source,anchor,batch,c,params)
            clone,clone_opt=operator.cloned(anchor,c,arch,opt)
            operator.same_step(anchor,opt,c,"native",batch,ops)
            operator.same_step(clone,clone_opt,c,"native",batch,ops)
            exact_opt(anchor,opt,clone,clone_opt,c.prior)
            stock_tensor=tuple(p.detach().clone() for p in clone.encoder.parameters() if p.requires_grad)
            guarded=tuple(p.detach().clone() for p in clone.parameters() if p is clone.prior)
            clone_params=tuple(p for p in clone.encoder.parameters() if p.requires_grad)
            state=[(id(p),tuple((key, value.detach().clone()) for key,value in clone_opt.state[p].items()))
                   for p in clone.parameters()]
            stock=flat(torch,params)-base
            branch,points=finite_pairs(torch,gradients,stock,sham_seed*20+index)
            eligibility[branch]+=1
            if points is None:
                continue
            g,h,magnitude,projected,rescaled,sham,cosine=points
            lanes={}
            stats={}
            for arm,step in zip(ARMS,(stock,projected,rescaled,sham),strict=True):
                if arm!="stock":
                    copy_at_base(torch,clone_params,base,step)
                current=flat(torch,clone_params)-base
                lanes[arm]=fresh_readout(torch,operator,clone,probe,c)
                stats[arm]={"normal_signed_displacements_over_stock_step":[float(p.dot(current))/magnitude for p in (g,h)],
                            "relative_endpoint_error":float((current-step).norm())/magnitude,
                            "relative_endpoint_norm":float(current.norm())/magnitude,
                            "relative_chord_from_stock":float((current-stock).norm())/magnitude}
            projected_stats=stats["projected"]
            need(max(projected_stats["normal_signed_displacements_over_stock_step"])<=-.020,
                 "stored constrained encoder displacement fails margin after rounding")
            need(max(abs(stats[aim]["relative_endpoint_norm"]-projected_stats["relative_endpoint_norm"])
                     for aim in ("norm_only","chord_sham")) <= .003
                 and abs(stats["chord_sham"]["relative_chord_from_stock"]-
                         projected_stats["relative_chord_from_stock"]) <= .003,
                 "stored controls fail relative matched geometry")
            need(all(p is clone.prior and torch.equal(p.detach(),q) for p,q in
                     zip((p for p in clone.parameters() if p is clone.prior),guarded,strict=True)),"nonencoder trainable prior changed")
            need(all(id(p)==expected_id and torch.equal(clone_opt.state[p][key],value) for p,(expected_id,buf) in
                     zip(clone.parameters(),state,strict=True) for key,value in buf),"counterfactual changed post-Adam moments")
            with torch.no_grad():
                for p,value in zip(clone_params,stock_tensor,strict=True):
                    p.copy_(value)
            exact_opt(anchor,opt,clone,clone_opt,c.prior)
            changes={arm:list(map(lambda pair:pair[0]-pair[1],zip(lanes[arm],prior_before,strict=True))) for arm in ARMS}
            record.append({"sample":index,"active_set":branch,"gradient_correlation":cosine,
                           "signs_and_geometry":stats,"fresh_objective_changes":changes,
                           "strict_both_factors_improve":{a:min(-x for x in changes[a][:2])>0 for a in ARMS}})
        need(sum(eligibility.values())==len(train)-WARM==SAMPLES,"E386 registered states census differs")
        rows[str(seed)]={"exact_native_optimizer_state_checks":SAMPLES,"source_tape_sha256":train_receipt["x_sha256"],
                         "eligibility_scope_counts":dict(eligibility),"qualified_snapshots":record}
    check_envelope(c,start)
    return parent.write(args.output,{"study":STUDY,"stage_manifest_sha256":args.stage_sha256,
           "protocol_sha256":sha(HERE/"PROSPECTIVE_E386.md"),"E374_generated_sha256":E374_CANARY,"E376_sha256":E376_SAFE,
           "architecture":arch,"runtime":runtime,"all_fixed_sample_states_completed":True,
           "analysis_by_seed":rows,"fresh_probe_tape_sha256":probe_receipt["x_sha256"],
           "generated_probe_episodes":FRESH_BATCHES*12,"all_token_sources_distinct":True,
           "allocator":c.prior.memory("cuda"),"application_s":perf_counter()-start,
           "no_parent_fitted_checkpoints_native_or_held_inputs_read":True})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("e374-stage","e374-canary","e376-safe","e360-stage","e349-stage","e340-stage","e337-stage",
                 "e337-safe","canary","prepared","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",required=True)
    args=parser.parse_args()
    import torch

    print(run(args,torch))
