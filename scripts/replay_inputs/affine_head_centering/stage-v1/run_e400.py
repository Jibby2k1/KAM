"""Paired generated training of exact initial affine-head parameterizations."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE=Path(__file__).resolve().parent
STUDY="kam-e400-affine-head-centered-training-v1"
E386="aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
E397={"K4-adaptive":"81605df9d1798dbd0229db06b18f7c4224eee2aceb890aba1953098042421ed6",
      "T1-adaptive":"3df40dfbc25b62271301cfaae502da9a5fb1ba2a0210b0abb3ebd64a760e861a"}
SEEDS=(400009,400023,400037,400053,400071)
CAL,UPDATES,HELD=8,192,16
AGES=(0,24,72,192)
ARMS=("zero-offset","mean-centered","orthogonal-offset")


def need(condition,message):
    if not condition:
        raise ValueError(message)


def quantity(blob):
    return sha256(blob).hexdigest()


def centered_offset(torch, offset, seed):
    g=torch.Generator(device=offset.device).manual_seed(seed)
    test=torch.randn(offset.shape,device=offset.device,dtype=torch.float64,generator=g)
    n=float(offset.norm())
    unit=offset/n
    test=test-test.dot(unit)*unit
    other=(n*test/test.norm()).float()
    need(abs(float(offset.dot(other.double())))<=1e-6*n*n and
         abs(float(other.double().norm())-n)<=1e-6*n,"matched offset orthogonality missed")
    return other


def affine(torch, original, mu):
    class Head(torch.nn.Linear):
        def __init__(self):
            super().__init__(original.in_features,original.out_features,bias=True,
                             device=original.weight.device,dtype=original.weight.dtype)
            with torch.no_grad():
                self.weight.copy_(original.weight)
                self.bias.zero_()
            self.register_buffer("initial_weight",original.weight.detach().clone())
            self.register_buffer("offset",mu.detach().clone())

        def forward(self, x):
            effective=self.bias-torch.nn.functional.linear(self.offset,self.weight-self.initial_weight)
            return torch.nn.functional.linear(x,self.weight)+effective

    return Head()


def calibration_mean(torch, model, batches):
    panels=[]
    def capture(_module,args):
        panels.append(args[0][:,-1,:].detach().double())
    hook=model.encoder.lm_head.register_forward_pre_hook(capture)
    raw=[]
    try:
        with torch.no_grad():
            for x,_,_ in batches:
                raw.append(model.encoder(x.flatten(0,1))[:,-1].detach().clone())
    finally:
        hook.remove()
    need(len(panels)==len(batches) and all(v.ndim==2 for v in panels),"calibration shape changed")
    mu=torch.cat(panels).mean(0)
    need(bool(torch.isfinite(mu).all()) and float(mu.norm())>0,"invalid mean feature")
    return mu,raw


def read_calibration(torch, model, batches):
    with torch.no_grad():
        return [model.encoder(x.flatten(0,1))[:,-1].detach().clone() for x,_,_ in batches]


def objective(torch, oracle, model, batch, c, ops):
    x,y,t=batch
    raw,feature,pred=oracle.feature_triplet(model,x,y,c.adaptive)
    error=(feature-t).square()
    factors=(float(error[...,:2].sum(-1).mean()),float(error[...,2:].sum(-1).mean()))
    cotangents=ops.raw_vjps(raw,feature,t)[3]
    head=model.encoder.lm_head.weight
    gradients=tuple(ops.vector(raw,(head,),value) for value in cotangents)
    denom=float(gradients[0].norm()*gradients[1].norm())
    cos=float(gradients[0].dot(gradients[1]))/denom if denom>0 else None
    need(cos is None or abs(cos)<=1+1e-8,"calibration factor cosine differs")
    return factors,cos


def summarize(rows):
    points={}
    draws=list(product(range(len(SEEDS)),repeat=len(SEEDS)))
    def quantile(data,p):
        rank=p*(len(data)-1)
        index=int(rank)
        return data[index]+(rank-index)*(data[min(index+1,len(data)-1)]-data[index])
    for control in (ARMS[0],ARMS[2]):
        paired=[[row[control][0]-row[ARMS[1]][0], row[control][1]-row[ARMS[1]][1],
                 row[ARMS[1]][2]-row[control][2]] for row in rows]
        observed=[mean(row[i] for row in paired) for i in range(3)]
        simulated=[sorted(mean(paired[pos][i] for pos in draw) for draw in draws) for i in range(3)]
        ci=[[quantile(d,.025),quantile(d,.975)] for d in simulated[:2]]
        signs=[sum(row[i]>0 for row in paired) for i in (0,1)]
        harm=quantile(simulated[2],.95)
        points[control]={"mean_two_factor_loss_reduction":observed[:2],"paired_95_intervals":ci,
            "favorable_seeds_by_factor":signs,"mean_causal_nMSE_increase":observed[2],
            "causal_one_sided_95_upper":harm,
            "passes":min(observed[:2])>=.01 and min(x[0] for x in ci)>0 and min(signs)>=4 and harm<=.01}
    return points


def run(args, torch, inherited):
    start=perf_counter()
    prior,parent,source,c,runtime,operations,_=inherited.inherit(args)
    from source_e340 import all_seed_values

    context=parent.read(args.e397_safe,E397[args.arch])
    need(context["runtime"]==runtime and context["architecture"]==args.arch and
         context["fully_exact_stock_clones"]==40 and not context["decision"]["passes_eligibility"]
         and context["head_pair_geometry"]["centered-component"]["at_most_minus_095"]==0,
         "E397 antecedent differs")
    registered={s+offset for s in SEEDS for offset in (0,1000,2000,3000,4000)}
    need(len(registered)==5*len(SEEDS) and registered.isdisjoint(
         all_seed_values([c.lock,c.inherited,c.model_plan])|set(inherited.SEEDS)|{inherited.FRESH_SEED}),
         "new role seeds overlap")
    results=[]
    seed_receipts=[]
    seen=set()
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS:
        scopes=(("calibration",1000,CAL),("train",2000,UPDATES))
        work={}
        for name,offset,batches in scopes:
            inputs,receipt,identity=prior.make_batches(c,seed+offset,"kam-e400-"+name+"-v1",0,batches)
            need(len(identity)==12*batches and seen.isdisjoint(identity),"exact generated carrier overlap")
            seen.update(identity)
            work[name]=inputs,receipt
        cal,train=work["calibration"][0],work["train"][0]
        reference=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
        raw_mu,initial=calibration_mean(torch,reference,cal)
        mean_mu=raw_mu.float()
        orthogonal=centered_offset(torch,mean_mu.double(),seed+4000)
        records=[]
        models={}
        for arm,offset in zip(ARMS,(torch.zeros_like(mean_mu),mean_mu,orthogonal),strict=True):
            model=c.prior.model(c.model_plan,seed,args.arch,"cuda").train()
            model.encoder.lm_head=affine(torch,model.encoder.lm_head,offset)
            initial_arm=read_calibration(torch,model,cal)
            need(all(operations.exact(x,y) for x,y in zip(initial,initial_arm,strict=True)),"initial logits changed")
            optimizer=c.prior.optimize(c.model_plan,model,"cuda")
            widths=sum(p.numel() for p in model.parameters() if p.requires_grad)
            visual={}
            timed=perf_counter()
            for age in range(UPDATES+1):
                inherited.check_envelope(c,start)
                if age in AGES:
                    visual[str(age)]=objective(torch,prior,model,cal[0],c,operations)
                if age<UPDATES:
                    prior.same_step(model,optimizer,c,"native",train[age],operations)
            records.append({"arm":arm,"parameters":widths,"calibration_age_observations":visual,
                            "train_and_diagnostic_s":perf_counter()-timed})
            models[arm]=model
        need(len({r["parameters"] for r in records})==1,"unmatched affine parameter counts")
        hold,held_receipt,identity=prior.make_batches(c,seed+3000,"kam-e400-fresh-evaluation-v1",0,HELD)
        need(len(identity)==12*HELD and seen.isdisjoint(identity),"held generated carrier overlaps")
        seen.update(identity)
        outcomes={arm:inherited.fresh_readout(torch,prior,model,hold,c) for arm,model in models.items()}
        need(all(isfinite(value) for result in outcomes.values() for value in result),"invalid held metric")
        results.append(outcomes)
        seed_receipts.append({"seed":seed,"calibration_source":work["calibration"][1]["x_sha256"],
              "training_source":work["train"][1]["x_sha256"],"held_source":held_receipt["x_sha256"],
              "measured_mean_norm":float(mean_mu.double().norm()),"held_outcomes":outcomes,
              "branches":records})
    decision=summarize(results)
    return parent.write(args.output,{"study":STUDY,"stage_sha256":args.stage_sha256,"architecture":args.arch,
          "protocol_sha256":inherited.sha(HERE/"PROSPECTIVE_E400.md"),"E397_sha256":E397[args.arch],
          "runtime":runtime,"initial_forward_bitwise_equal":True,"same_parameter_counts":True,"updates":UPDATES,
          "training_labels_per_branch":UPDATES*12,"fresh_episodes_per_seed":HELD*12,
          "decisions":decision,"passes_both_controls":all(r["passes"] for r in decision.values()),
          "mean_held_by_arm":{arm:[mean(row[arm][i] for row in results) for i in range(3)] for arm in ARMS},
          "receipts_by_seed":seed_receipts,"memory":c.prior.memory("cuda"),
          "application_s":perf_counter()-start,"used_native_or_earlier_held_data":False})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("e386-stage","e374-stage","e374-canary","e376-safe","e360-stage","e349-stage","e340-stage",
                "e337-stage","e337-safe","canary","prepared","e397-safe","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--arch",choices=("K4-adaptive","T1-adaptive"),required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.e386_stage.resolve()))
    inherited=import_module("run_e386")
    need(Path(inherited.__file__).resolve()==args.e386_stage.resolve()/"run_e386.py","source module shadowed")
    inherited.pins(args.e386_stage,"E386_STAGE.sha256",E386)
    inherited.pins(HERE,"E400_STAGE.sha256",args.stage_sha256)
    import torch

    print(run(args,torch,inherited))
