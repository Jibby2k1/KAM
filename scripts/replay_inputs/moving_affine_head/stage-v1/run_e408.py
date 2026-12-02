"""Train a mean-following affine head with matched transported-moment controls."""
from argparse import ArgumentParser
from importlib import import_module
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

from head_moments_e408 import HeadMoments


HERE=Path(__file__).resolve().parent
STUDY="kam-e408-moving-affine-head-training-v1"
E386_STAGE="aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
E400_STAGE="4b10794a7c3d0e8cbbbc2f123c58c5b66f38a23cd6fd87e738b160b6e35cea72"
E404_TERMINALS={"K4-adaptive":"790db7e5f5088c1c908dfa267962445553332b59ee6ba6e7371df6aaa432fbe9",
                "T1-adaptive":"36d5d0836e3329758c2bc0ed1691e056c2f5e2a814b1f339b0b2033aa509e2c0"}
SEEDS=(408017,408029,408043,408059,408071)
CAL,TRAIN,EVAL=8,240,16
ARMS=("zero","fixed","moving","orthogonal")
AGES=(0,24,72,192,239)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def make_head(torch,stock):
    class Head(torch.nn.Linear):
        def forward(self,x):
            return torch.nn.functional.linear(x,self.weight)+self.bias
    head=Head(stock.in_features,stock.out_features,bias=True,device=stock.weight.device,dtype=stock.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(stock.weight)
        head.bias.zero_()
    return head


def offpath(torch,model,batch,prior,c,ops):
    h=[]
    hook=model.encoder.lm_head.register_forward_pre_hook(lambda _m,args:h.append(args[0][:,-1,:].detach()))
    try:
        raw,feature,pred=prior.feature_triplet(model,batch[0],batch[1],c.adaptive)
    finally:
        hook.remove()
    require(len(h)==1 and h[0].shape[0]==raw.numel()//4,"affine state geometry changed")
    errors=(feature-batch[2]).square()
    auxiliary=errors.sum(-1).mean()
    causal=(pred-batch[1]).square().mean()
    return h[0].double(),raw,feature,causal+.25*auxiliary


def cosine_at(raw,feature,h,center,teacher,ops):
    _,_,_,parts=ops.raw_vjps(raw,feature,teacher)
    shifted=h-center
    a,b=(value.reshape(-1,4).double().T@shifted for value in parts)
    norm=float(a.norm()*b.norm())
    return float(a.flatten().dot(b.flatten()))/norm if norm>1e-20 else None


def summarize(results):
    draws=list(product(range(len(SEEDS)),repeat=len(SEEDS)))
    def q(values,prob):
        rank=prob*(len(values)-1)
        i=int(rank)
        return values[i]+(rank-i)*(values[min(i+1,len(values)-1)]-values[i])
    output={}
    for other in ("zero","fixed","orthogonal"):
        pairs=[[row[other][0]-row["moving"][0],row[other][1]-row["moving"][1],
                row["moving"][2]-row[other][2]] for row in results]
        point=[mean(p[i] for p in pairs) for i in range(3)]
        bands=[sorted(mean(pairs[j][i] for j in draw) for draw in draws) for i in range(3)]
        intervals=[[q(b,.025),q(b,.975)] for b in bands[:2]]
        positive=[sum(p[i]>0 for p in pairs) for i in (0,1)]
        harmful=q(bands[2],.95)
        output[other]={"point_reductions":point[:2],"paired_95_intervals":intervals,
                       "positive_seeds":positive,"late_nmse_mean_harm":point[2],"late_nmse_95_upper":harmful,
                       "passes":min(point[:2])>=.01 and min(i[0] for i in intervals)>0
                                and min(positive)>=4 and harmful<=.01}
    return output


def optimizer_pair(torch,c,model):
    head=model.encoder.lm_head
    all_opt=c.prior.optimize(c.model_plan,model,"cuda")
    config=all_opt.param_groups[0]
    common={key:config[key] for key in ("lr","betas","eps","weight_decay")}
    parameters=[p for p in model.parameters() if p is not head.weight and p is not head.bias]
    nominal={k:config[k] for k in ("amsgrad","maximize","foreach","capturable","differentiable","fused")}
    require(not any(nominal[k] for k in ("amsgrad","maximize","capturable","differentiable")),
            "unsupported original AdamW flags for coordinate steps")
    optimizer=torch.optim.AdamW(parameters,**common,**nominal)
    gauge=HeadMoments(torch,head.weight,head.bias,head.weight.detach().clone(),**common)
    require(len(optimizer.param_groups)==1 and len(parameters)==len(tuple(model.parameters()))-2,
            "body parameters were not split exactly")
    return optimizer,gauge


def run(args,torch,inherited,e400):
    started=perf_counter()
    oracle,parent,_source,c,runtime,ops,_=inherited.inherit(args)
    prior=parent.read(args.e404_terminal,E404_TERMINALS[args.arch])
    require(prior["architecture"]==args.arch and prior["runtime"]==runtime and
            prior["reports"]["fresh-training"]["passes_drift_diagnosis"] is True and
            prior["reports"]["fresh-training"]["late_release_counts"]==
            {"independent":17,"norm-placebo":0,"test-mean":18},"exact moving-center rationale differs")
    from source_e340 import all_seed_values

    local={s+offset for s in SEEDS for offset in (0,1000,2000,3000,4000)}
    exclude=all_seed_values([c.lock,c.inherited,c.model_plan])|{s+d for s in e400.SEEDS for d in range(0,8000,1000)}
    require(len(local)==5*len(SEEDS) and local.isdisjoint(exclude),"fresh seed scope differs")
    torch.cuda.reset_peak_memory_stats()
    all_inputs=set()
    results=[]
    seeds=[]
    for seed in SEEDS:
        roles={}
        for role,delta,count in (("calibration",1000,CAL),("training",2000,TRAIN)):
            tape,receipt,ids=oracle.make_batches(c,seed+delta,"kam-e408-"+role+"-v1",0,count)
            require(len(ids)==12*count and all_inputs.isdisjoint(ids),"fresh training scope role reused")
            all_inputs.update(ids)
            roles[role]=(tape,receipt)
        cal,train=roles["calibration"][0],roles["training"][0]
        reference=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
        origin,initial=e400.calibration_mean(torch,reference,cal)
        models={}
        states={}
        for arm in ARMS:
            model=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
            model.encoder.lm_head=make_head(torch,model.encoder.lm_head)
            visible=e400.read_calibration(torch,model,cal)
            require(all(ops.exact(a,b) for a,b in zip(initial,visible,strict=True)),"actual initial affine logits changed")
            models[arm]=model
            states[arm]=optimizer_pair(torch,c,model)
        counts={sum(p.numel() for p in v.parameters()) for v in models.values()}
        require(len(counts)==1,"moving and control model capacity differs")
        diagnostics=[]
        moment_audit={arm:{"minimum_unclipped_second_moment":0.,"clamped_entries":0,"maximum_clamped_magnitude":0.,
                          "maximum_roundoff_bound":0.} for arm in ARMS}
        clock_start=perf_counter()
        for index,block in enumerate(train):
            inherited.check_envelope(c,started)
            features={}
            for arm in ARMS:
                model=models[arm]
                model.zero_grad(set_to_none=True)
                features[arm]=offpath(torch,model,block,oracle,c,ops)
            h=features["moving"][0]
            center=h.mean(0)
            shift=center-origin
            placebo=origin+(e400.centered_offset(torch,shift,(seed+4000)*TRAIN+index).double()
             if float(shift.norm())>1e-12 else shift)
            offsets={"zero":torch.zeros_like(origin),"fixed":origin,"moving":center,"orthogonal":placebo}
            if index in AGES:
                diagnostics.append({"pre_update_age":index,"moving_displacement":float(shift.norm()),
                    "orthogonal_displacement":float((placebo-origin).norm()),"factor_head_cosine":{
                    arm:cosine_at(features[arm][1],features[arm][2],features[arm][0],value,block[-1],ops)
                    for arm,value in offsets.items()}})
            for arm,(body,head) in states.items():
                features[arm][3].backward()
                moved=head.step(offsets[arm])
                summary=moment_audit[arm]
                summary["clamped_entries"]+=moved["clamped_second_moment_entries"]
                summary["minimum_unclipped_second_moment"]=min(summary["minimum_unclipped_second_moment"],
                                                            moved["minimum_unclipped_second_moment"])
                summary["maximum_clamped_magnitude"]=max(summary["maximum_clamped_magnitude"],
                                                         moved["maximum_clamped_second_moment"])
                summary["maximum_roundoff_bound"]=max(summary["maximum_roundoff_bound"],
                                                     moved["maximum_absolute_second_moment_bound"])
                body.step()
        torch.cuda.synchronize()
        training_s=perf_counter()-clock_start
        held,outcome,ids=oracle.make_batches(c,seed+3000,"kam-e408-new-held-factor-v1",0,EVAL)
        require(len(ids)==12*EVAL and all_inputs.isdisjoint(ids),"held source role reused")
        all_inputs.update(ids)
        scores={arm:inherited.fresh_readout(torch,oracle,model,held,c) for arm,model in models.items()}
        require(all(isfinite(score) for cell in scores.values() for score in cell),"invalid fresh metric")
        results.append(scores)
        seeds.append({"seed":seed,"parameter_count":counts.pop(),"held_scores":scores,
                      "trajectory_diagnostics":diagnostics,"head_moment_roundoff":moment_audit,"group_wall_s":training_s,"held_source_sha256":outcome["x_sha256"],
                      "train_source_sha256":roles["training"][1]["x_sha256"],
                      "calibration_source_sha256":roles["calibration"][1]["x_sha256"]})
    tests=summarize(results)
    return parent.write(args.output,{"study":STUDY,"stage_sha256":args.stage_sha256,"architecture":args.arch,
                "protocol_sha256":inherited.sha(HERE/"PROSPECTIVE_E408.md"),"E404_terminal":E404_TERMINALS[args.arch],
                "runtime":runtime,"seeds":seeds,"training_updates":TRAIN,"held_episodes_per_seed":EVAL*12,
                "exact_initial_native_affine_equivalence":True,"same_generated_roles":True,"all_controls_pass":
                all(choice["passes"] for choice in tests.values()),"tests":tests,
                "mean_metrics_by_arm":{a:[mean(row[a][i] for row in results) for i in range(3)] for a in ARMS},
                "native_or_previous_held_data_opened":False,"application_s":perf_counter()-started,
                "allocator":c.prior.memory("cuda")})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("e404-terminal","e400-stage","e386-stage","e374-stage","e374-canary","e376-safe","e360-stage","e349-stage",
                "e340-stage","e337-stage","e337-safe","canary","prepared","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",choices=("K4-adaptive","T1-adaptive"),required=True)
    args=parser.parse_args()
    scope=args.e386_stage.resolve()
    sys.path.insert(0,str(scope))
    inherited=import_module("run_e386")
    require(Path(inherited.__file__).resolve()==scope/"run_e386.py","pinned E386 module shadowed")
    inherited.pins(scope,"E386_STAGE.sha256",E386_STAGE)
    source=inherited.pins(args.e400_stage,"E400_STAGE.sha256",E400_STAGE)
    inherited.pins(HERE,"E408_STAGE.sha256",args.stage_sha256)
    sys.path.insert(0,str(source))
    e400=import_module("run_e400")
    require(Path(e400.__file__).resolve()==source/"run_e400.py","pinned E400 module shadowed")
    import torch

    print(run(args,torch,inherited,e400))
