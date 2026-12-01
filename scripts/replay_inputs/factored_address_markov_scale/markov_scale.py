"""Run matched factored address schedules on a frozen width-64 Markov generator."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from math import isclose, log, sqrt
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
PIN = "561f0f00c81cc454be019424c9b362d321452d68ba2a49fc5da5f6d353233a4f"
ARMS = ("fixed_nll", "warm_nll")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_hash(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def configuration(plan):
    grid = [(h, l) for h in range(8) for l in range(8)]
    held = [(h, l) for h, l in grid if l in (h, (h+4)%8)]
    held_set = set(held)
    known = [pair for pair in grid if pair not in held_set]
    known_index = {pair: i for i,pair in enumerate(known)}
    corners = np.array([[
        (known_index[h,y], known_index[x,y], known_index[x,l])
        for x,y in grid if {(h,y), (x,y), (x,l)} <= known_index.keys()
    ] for h,l in held])
    idx = np.arange(plan["data"]["width"], dtype=np.float64)
    require(len(known) == plan["data"]["known"] and len(held) == plan["data"]["held"]
            and len(grid) == len(idx), "Code/candidate geometry differs")
    return known,held,corners,idx


def design(codes):
    high,low=np.asarray(codes).T
    return np.concatenate((np.eye(8)[high][:,1:], np.eye(8)[low]),axis=-1)


def address(codes):
    high,low=np.asarray(codes).T
    return 8*high+low


def schedule(plan, arm):
    r = plan["reader"]
    if arm == "fixed_nll":
        return np.full(r["adam"]["steps"],r["fixed_tau"],dtype=np.float64)
    require(arm == "warm_nll", "Unknown objective arm")
    return np.repeat(r["warm_tau"],r["warm_lengths"])


def markov(rng, shape, copy):
    context = rng.integers(0,8,shape,dtype=np.uint8)
    for position in range(1,shape[-1]):
        retain = rng.random(shape[:-1]) < copy
        context[...,position] = np.where(retain,context[...,position-1],context[...,position])
    return context


def labels_at(rows, indices):
    return np.take_along_axis(rows,indices[...,None,None],axis=-1)[...,0]


def train_rows(plan, known):
    info=plan["data"]
    rng=np.random.default_rng(info["seed"]["train"])
    shape=(info["streams"],len(known),info["train_examples_per_code"],info["width"])
    context=markov(rng,shape,info["copy_probability"])
    clean=labels_at(context,address(known)[None,:])
    corruption=rng.random(clean.shape)<info["training_label_noise"]
    nonzero=rng.integers(1,8,clean.shape,dtype=np.uint8)
    observed=np.where(corruption,(clean+nonzero)%8,clean)
    require(np.array_equal(observed!=clean,corruption),"Observed label corruption made no change")
    return context,observed


def weights(params, features, tau, candidates, center):
    mapped=center+params@features.T
    offset=candidates[None,None,:]-mapped[:,:,None]
    logits=-tau*offset**2
    exponential=np.exp(logits-logits.max(axis=-1,keepdims=True))
    distribution=exponential/exponential.sum(axis=-1,keepdims=True)
    return mapped,offset,distribution


def nll_gradient(params,features,match,tau,candidates,plan):
    r=plan["reader"]
    floor=r["uniform_label_floor_mass"]
    ridge=r["adam"]["ridge"]
    _,gap,w=weights(params,features,tau,candidates,r["center_candidate_index"])
    matching_mass=(w[:,:,None,:]@match)[:,:,0]
    prob=(1-floor)*matching_mass+floor/8
    centered_gap=gap-(w*gap).sum(axis=-1,keepdims=True)
    slope=2*tau*w*centered_gap
    mass_derivative=(1-floor)*(slope[:,:,None,:]@match)[:,:,0]
    grad=-(mass_derivative/prob).mean(axis=-1)@features/features.shape[0]+2*ridge*params
    loss=-np.log(prob).mean(axis=(1,2))+ridge*(params**2).sum(axis=-1)
    return loss,grad


def rounded(params,features,plan):
    center=plan["reader"]["center_candidate_index"]+params@features.T
    return center,np.rint(center).astype(np.int64)


def direct(context,observed,corners):
    votes=np.count_nonzero(context==observed[...,None],axis=-2)
    fitted=np.argmax(votes,axis=-1)
    candidate=fitted[:,corners]
    completion=candidate[...,0]-candidate[...,1]+candidate[...,2]
    return fitted,np.floor(np.median(completion,axis=-1)).astype(np.int64)


def evaluate_tiny_scalar(params, features, match, tau, positions, plan):
    """Independent scalar loss to catch axis, floor and reduction errors."""
    r=plan["reader"]
    f=r["uniform_label_floor_mass"]
    values=[]
    for stream,parameter in enumerate(params):
        losses=[]
        for index,feature in enumerate(features):
            mu=r["center_candidate_index"]+sum(x*y for x,y in zip(feature,parameter,strict=True))
            z=[-tau*(candidate-mu)**2 for candidate in positions]
            e=np.exp(np.array(z)-max(z))
            w=e/sum(e)
            for example in range(match.shape[-1]):
                p=(1-f)*sum(weight*hit for weight,hit in zip(w,match[stream,index,:,example],strict=True))+f/8
                losses.append(-log(p))
        values.append(sum(losses)/len(losses)+r["adam"]["ridge"]*sum(parameter**2))
    return np.asarray(values)


def fixture(plan, geometry):
    known,held,corners,positions=geometry
    a=address(known)
    blocks=a[corners]
    require(corners.shape==(16,24,3) and np.all(blocks[...,0]-blocks[...,1]+blocks[...,2]==address(held)[:,None]),
            "Direct rectangle coverage or additive coordinate identity differs")
    require(np.linalg.matrix_rank(design(known))==plan["reader"]["parameters"]==15,
            "Known design does not determine all 15 offsets")
    for side in (0,1):
        require(np.array_equal(np.bincount(np.asarray(known)[:,side]),np.full(8,6))
                and np.array_equal(np.bincount(np.asarray(held)[:,side]),np.full(8,2)),
                "Code identities are not balanced")
    synthetic=np.zeros((1,len(known),2,len(positions)),dtype=np.uint8)
    synthetic[0,np.arange(len(known)),:,a]=1
    local,novel=direct(synthetic,np.ones(synthetic.shape[:-1],dtype=np.uint8),corners)
    require(np.array_equal(local[0],a) and np.array_equal(novel[0],address(held)),
            "Independent direct fixture does not recover exact addresses")
    require(direct(np.zeros_like(synthetic),np.ones(synthetic.shape[:-1],dtype=np.uint8),corners)[0].max()==0,
            "Direct comparator does not use the lowest index on a tie")
    initial=.004*(31/63)**2
    intended=[initial*(.5/initial)**(log(value/.004)/log(.5/.004)) for value in (.004,.02,.09,.5)]
    require(all(isclose(a,b,rel_tol=1e-13) for a,b in zip(intended,plan["reader"]["warm_tau"],strict=True))
            and plan["reader"]["warm_tau"][-1]==plan["reader"]["fixed_tau"]==.5
            and all(len(schedule(plan,arm))==plan["reader"]["adam"]["steps"] for arm in ARMS),
            "Warm schedule or fixed shape differs")

    rng=np.random.default_rng(plan["data"]["seed"]["fixture"])
    parameters=rng.normal(0,.02,(2,15))
    features=design(known[:6])
    masks=rng.integers(0,2,(2,len(features),len(positions),5)).astype(np.float64)
    masks[:,:,:,0]=0.0
    max_error=0.0
    max_scalar=0.0
    for tau in plan["reader"]["warm_tau"]:
        value,grad=nll_gradient(parameters,features,masks,tau,positions,plan)
        scalar=evaluate_tiny_scalar(parameters,features,masks,tau,positions,plan)
        max_scalar=max(max_scalar,float(np.max(abs(value-scalar))))
        for column in range(parameters.shape[-1]):
            step=np.zeros_like(parameters)
            step[:,column]=1e-5
            forward=nll_gradient(parameters+step,features,masks,tau,positions,plan)[0]
            backward=nll_gradient(parameters-step,features,masks,tau,positions,plan)[0]
            max_error=max(max_error,float(np.max(abs((forward-backward)/2e-5-grad[:,column]))))
    copy=plan["data"]["copy_probability"]
    eta=plan["data"]["training_label_noise"]
    generated=markov(rng,(20000,64),copy)
    clean=generated[:,32]
    noise=rng.random(len(clean))<eta
    observed=np.where(noise,(clean+rng.integers(1,8,len(clean),dtype=np.uint8))%8,clean)
    lag=(0,1,2,6,23)
    actual=[float(np.mean(generated[:,32+x]==observed)) for x in lag]
    expected=[.125+(.875-eta)*copy**x for x in lag]
    markov_error=max(abs(x-y) for x,y in zip(actual,expected,strict=True))
    f=plan["fidelity"]
    require(max_error<f["max_gradient_error"] and max_scalar<f["max_tiny_scalar_objective_error"]
            and markov_error<f["max_markov_fixture_match_error"],"Gradient or generator fixture missed")
    return {"passes":True,"fixed_geometry":{"known":len(known),"held":len(held),"rank":15,"rectangles_per_code":24},
            "gradient_finite_difference_max_error":max_error,"independent_scalar_loss_max_error":max_scalar,
            "markov_fixture":{"distance":list(lag),"expected_noisy_match":expected,
                              "observed_noisy_match":actual,"maximum_error":markov_error},
            "nominal_gaussian_sigma_bins":[1/sqrt(2*tau) for tau in plan["reader"]["warm_tau"]],
            "noiseless_direct_fixture_passes":True,"before_any_fit_or_held_array":True}


def fit_arm(init,features,match,goal,positions,plan,arm,cpu_deadline):
    cfg=plan["reader"]["adam"]
    params=init.copy()
    momentum=np.zeros_like(params)
    squared=np.zeros_like(params)
    path=schedule(plan,arm)
    receipts={}
    for step in range(cfg["steps"]+1):
        tau=path[min(step,len(path)-1)]
        loss,grad=nll_gradient(params,features,match,tau,positions,plan)
        require(np.isfinite(loss).all() and np.isfinite(grad).all(),"Non-finite optimized answer loss")
        if step in plan["reader"]["checkpoint_steps"]:
            require(process_time()<=cpu_deadline,"Registered fit process budget exhausted")
            center,preclip=rounded(params,features,plan)
            clipped=np.clip(preclip,0,len(positions)-1)
            receipts[str(step)]={"tau":float(tau),"mean_objective":float(loss.mean()),
                                 "known_hard_address_exact":float(np.mean(clipped==goal)),
                                 "out_of_range_center_fraction":float(np.mean((center<0)|(center>len(positions)-1))),
                                 "parameter_sha256":array_hash(params)}
        if step==cfg["steps"]:
            break
        t=step+1
        beta1,beta2=cfg["beta1"],cfg["beta2"]
        momentum=beta1*momentum+(1-beta1)*grad
        squared=beta2*squared+(1-beta2)*grad*grad
        params-=cfg["learning_rate"]*(momentum/(1-beta1**t))/(np.sqrt(squared/(1-beta2**t))+cfg["epsilon"])
    return params,receipts


def fit(work,plan,geom):
    started,started_cpu=perf_counter(),process_time()
    work.mkdir(mode=0o700)
    preflight=fixture(plan,geom)
    save(work/"preflight.json",preflight)
    print("Independent scalar loss, gradient, exact direct and Markov fixtures passed",flush=True)
    known,_,corners,positions=geom
    features=design(known)
    goal=address(known)[None,:]
    context,observed=train_rows(plan,known)
    match=np.ascontiguousarray((context==observed[...,None]).transpose(0,1,3,2),dtype=np.float64)
    rng=np.random.default_rng(plan["data"]["seed"]["init"])
    init=rng.normal(0,plan["reader"]["adam"]["initial_sigma"],(len(context),features.shape[-1]))
    direct_known,direct_held=direct(context,observed,corners)
    arrays={"direct_known_preclip":direct_known,"direct_held_preclip":direct_held}
    result={}
    for arm in ARMS:
        params,trace=fit_arm(init,features,match,goal,positions,plan,arm,
                             started_cpu+plan["budget"]["maximum_fit_process_seconds"])
        arrays[arm]=params
        result[arm]=trace
        print("Sealed matched training trajectory",arm,flush=True)
    private=work/"private-fits.npz"
    with private.open("xb") as handle:
        np.savez(handle,**arrays)
    save(work/"fit-seal.json",{
        "protocol_sha256":digest(PROTOCOL),"runner_sha256":digest(Path(__file__)),
        "preflight_sha256":digest(work/"preflight.json"),"private_fit_sha256":digest(private),
        "fit_context_sha256":array_hash(context),"fit_observed_labels_sha256":array_hash(observed),
        "initial_parameter_sha256":array_hash(init),"fit_array_sha256":{k:array_hash(v) for k,v in arrays.items()},
        "trajectory":result,"held_context_generated":False,"test_seed_used":False,
        "both_adam_updates":plan["reader"]["adam"]["steps"],
        "cpu_workers":1,"wall_seconds":perf_counter()-started,"process_seconds":process_time()-started_cpu})
    print("Both fitted schedules and the direct estimator sealed before any held contexts",flush=True)


def address_summary(center,preclip,truth,width):
    exact=np.clip(preclip,0,width-1)==truth[None,:]
    unclipped=preclip==truth[None,:]
    real_outside=(center<0)|(center>width-1)
    signed=np.clip(preclip,0,width-1)-truth[None,:]
    edge=(truth==0)|(truth==width-1)
    group={}
    for label,mask in (("edge",edge),("interior",~edge)):
        if not mask.any():
            continue
        group[label]={"codes":int(mask.sum()),"exact":float(exact[:,mask].mean()),
                      "unclipped_exact":float(unclipped[:,mask].mean()),
                      "center_out_of_support_fraction":float(real_outside[:,mask].mean()),
                      "correct_only_after_clipping":int((exact[:,mask] & ~unclipped[:,mask]).sum())}
    raw={str(v):int(np.sum(signed==v)) for v in (-2,-1,0,1,2)}
    raw["less_than_minus_two"]=int(np.sum(signed < -2))
    raw["greater_than_two"]=int(np.sum(signed > 2))
    return {
      "macro_exact":float(exact.mean()),"all_exact":float(exact.all(axis=1).mean()),
      "unclipped_macro_exact":float(unclipped.mean()),"unclipped_all_exact":float(unclipped.all(axis=1).mean()),
      "center_out_of_support_fraction":float(real_outside.mean()),
      "preclip_integer_out_of_support_fraction":float(((preclip<0)|(preclip>width-1)).mean()),
      "correct_only_after_clipping":int(np.sum(exact & ~unclipped)),
      "mean_absolute_hard_address_error":float(abs(signed).mean()),
      "edges":group,"signed_clipped_lag_errors":raw,
    },exact


def held_answer_metrics(context,true_labels,center,positions,plan):
    floor=plan["reader"]["uniform_label_floor_mass"]
    nll=[]
    for start in range(0,len(context),8):
        cell=slice(start,start+8)
        delta=positions[None,None,:]-center[cell,:,None]
        logweight=-plan["reader"]["fixed_tau"]*delta**2
        logweight-=logweight.max(axis=-1,keepdims=True)
        raw=np.exp(logweight)
        w=raw/raw.sum(axis=-1,keepdims=True)
        masks=np.ascontiguousarray((context[cell]==true_labels[cell,...,None]).transpose(0,1,3,2),dtype=np.float64)
        p=(1-floor)*(w[:,:,None,:]@masks)[:,:,0]+floor/8
        nll.append(-np.log(p).mean(axis=(1,2)))
    return np.concatenate(nll)


def test_inputs(plan,held):
    cfg=plan["data"]
    rng=np.random.default_rng(cfg["seed"]["test"])
    return markov(rng,(cfg["streams"],len(held),cfg["test_examples_per_code"],cfg["width"]),
                  cfg["copy_probability"])


def load_fit(work,plan):
    file=work/"fit-seal.json"
    seal=load(file)
    require(seal["protocol_sha256"]==digest(PROTOCOL) and seal["runner_sha256"]==digest(Path(__file__))
            and seal["preflight_sha256"]==digest(work/"preflight.json")
            and load(work/"preflight.json")["passes"], "Fit's locked source or preflight differs")
    private=work/"private-fits.npz"
    require(not seal["held_context_generated"] and not seal["test_seed_used"]
            and seal["private_fit_sha256"]==digest(private)
            and seal["both_adam_updates"]==plan["reader"]["adam"]["steps"],
            "Fit seal is incomplete or no longer blind")
    with np.load(private,allow_pickle=False) as saved:
        arrays={key:saved[key] for key in saved.files}
    require(set(arrays)==set(ARMS)|{"direct_known_preclip","direct_held_preclip"}
            and {k:array_hash(v) for k,v in arrays.items()}==seal["fit_array_sha256"],
            "One fit array differs")
    for arm in ARMS:
        last=str(seal["both_adam_updates"])
        require(seal["trajectory"][arm]["0"]["parameter_sha256"]==seal["initial_parameter_sha256"]
                and seal["trajectory"][arm][last]["parameter_sha256"]==seal["fit_array_sha256"][arm],
                "Fit schedules do not share the same start or locked update budget")
    return seal,arrays


def interval(stream_differences,draws):
    values=np.asarray(stream_differences,dtype=np.float64)
    sampled=values[draws].mean(axis=1)
    return {"point":float(values.mean()),
            "paired95":np.quantile(sampled,(.025,.975)).tolist()}


def simultaneous(stream_values,draws,lo,hi):
    point=stream_values.mean(axis=0)
    sampled=stream_values[draws].mean(axis=1)
    radius=float(np.quantile(np.max(np.abs(sampled-point),axis=1),.95))
    return [{"point":float(p),"simultaneous95":[max(float(p)-radius,lo),min(float(p)+radius,hi)]} for p in point]


def grade(work,plan,geom):
    already=work/"aggregate.json"
    require(not already.exists() and not (work/"test-input-seal.json").exists(),
            "Held panel already opened in this run")
    known,held,corners,positions=geom
    seal,weights_fit=load_fit(work,plan)
    print("Verified the fit seal and both matched trajectories; creating the sealed fresh holdout",flush=True)
    before,old_labels=train_rows(plan,known)
    require(array_hash(before)==seal["fit_context_sha256"]
            and array_hash(old_labels)==seal["fit_observed_labels_sha256"],
            "Regenerated shared training arrays differ")
    baseline=direct(before,old_labels,corners)
    require(np.array_equal(baseline[0],weights_fit["direct_known_preclip"])
            and np.array_equal(baseline[1],weights_fit["direct_held_preclip"]),
            "Deterministic direct fit replay differs")
    context=test_inputs(plan,held)
    true_index=address(held)
    truth=labels_at(context,true_index[None,:])
    train_set={row.tobytes() for row in before.reshape(-1,len(positions))}
    test_set={row.tobytes() for row in context.reshape(-1,len(positions))}
    require(train_set.isdisjoint(test_set) and len(train_set)==before.size//len(positions)
            and len(test_set)==context.size//len(positions),"Split scope overlaps or repeats")
    save(work/"test-input-seal.json",{
      "fit_seal_sha256":digest(work/"fit-seal.json"),"test_context_sha256":array_hash(context),
      "test_clean_label_sha256":array_hash(truth),"train_contexts":len(train_set),"held_contexts":len(test_set),
      "exact_context_nonoverlap":True,"array_shape":list(context.shape)})
    rows={}
    flags={}
    for arm in (*ARMS,"direct_rectangle"):
        if arm=="direct_rectangle":
            known_preclip,held_preclip=baseline
            known_centers,held_centers=baseline
        else:
            params=weights_fit[arm]
            known_centers,known_preclip=rounded(params,design(known),plan)
            held_centers,held_preclip=rounded(params,design(held),plan)
        known_result,_=address_summary(known_centers,known_preclip,address(known),len(positions))
        held_result,hit=address_summary(held_centers,held_preclip,true_index,len(positions))
        hard=labels_at(context,held_preclip.clip(0,len(positions)-1))
        correct_hard=(hard==truth)
        if arm=="direct_rectangle":
            floor=plan["reader"]["uniform_label_floor_mass"]
            nll=-np.log((1-floor)*correct_hard+floor/8).mean(axis=(1,2))
        else:
            nll=held_answer_metrics(context,truth,held_centers,positions,plan)
        held_result.update({"hard_answer_exact":float(correct_hard.mean()),
                            "conditional_answer_nll":float(nll.mean()),"conditional_answer_ppl":float(np.exp(nll.mean())),
                            "incorrect_address_but_correct_answer_fraction":float((correct_hard & ~hit[...,None]).mean())})
        flags[arm]=hit
        rows[arm]={"known":known_result,"held":held_result}

    stats=plan["decisions"]
    streams=len(context)
    draws=np.random.default_rng(plan["data"]["seed"]["bootstrap"]).integers(0,streams,
                                                                            (stats["bootstrap_draws"],streams))
    base,warm,direct_es=(flags[key] for key in (*ARMS,"direct_rectangle"))
    def contrasts(one,two):
        return {"all16":interval(one.all(axis=1).astype(np.int8)-two.all(axis=1).astype(np.int8),draws),
                "held_macro":interval(one.mean(axis=1)-two.mean(axis=1),draws)}
    paired={"warm_minus_fixed":contrasts(warm,base),"warm_minus_direct":contrasts(warm,direct_es)}
    tables={arm:simultaneous(values.astype(float),draws,0,1) for arm,values in flags.items()}
    tables["warm_minus_fixed"]=simultaneous(warm.astype(float)-base.astype(float),draws,-1,1)
    per_code=[]
    for i,(high,low) in enumerate(held):
        per_code.append({"high":high,"low":low,"physical_lag":4+int(true_index[i]),
                         **{key:value[i] for key,value in tables.items()}})
    gates=stats["schedule_gate"]
    gain=paired["warm_minus_fixed"]["all16"]
    wr=rows["warm_nll"]
    checks={"all16_effect":gain["point"]>=gates["all16_delta_min"],
            "paired_interval":gain["paired95"][0]>gates["all16_lower95_strictly_above"],
            "warm_all16_floor":wr["held"]["all_exact"]>=gates["warm_all16_floor"],
            "warm_known_floor":wr["known"]["macro_exact"]>=gates["warm_known_macro_floor"],
            "warm_held_macro_floor":wr["held"]["macro_exact"]>=gates["warm_held_macro_floor"],
            "warm_worst_held_code_floor":min(warm.mean(axis=0))>=gates["warm_worst_held_code_floor"]}
    diff=paired["warm_minus_direct"]
    margins=stats["direct_comparison"]
    direct_checks={"all16_lower_interval":diff["all16"]["paired95"][0]>=margins["warm_minus_direct_all16_lower95_floor"],
                   "held_macro_lower_interval":diff["held_macro"]["paired95"][0]>=margins["warm_minus_direct_held_macro_lower95_floor"]}
    payload={"protocol_sha256":digest(PROTOCOL),"fit_seal_sha256":digest(work/"fit-seal.json"),
             "test_input_seal_sha256":digest(work/"test-input-seal.json"),"streams":streams,
             "known_codes":len(known),"held_codes":len(held),"arms":rows,"paired":paired,
             "schedule_gate":{"passes":all(checks.values()),"subgates":{k:bool(v) for k,v in checks.items()}},
             "direct_noninferiority":{"passes":all(direct_checks.values()),"subgates":direct_checks},
             "per_held_code":per_code}
    save(already,payload)
    print({"schedule_gate":payload["schedule_gate"],"all16_warm_minus_fixed":gain,
           "direct_noninferiority":payload["direct_noninferiority"]},flush=True)


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","fit","test"))
    parser.add_argument("--work",type=Path)
    args=parser.parse_args()
    require(digest(PROTOCOL)==PIN,"Registered plan changed")
    plan=load(PROTOCOL)
    geom=configuration(plan)
    if args.stage!="fixture":
        require(args.work is not None,"Private working directory required")
    with threadpool_limits(limits=1,user_api="blas"):
        info=threadpool_info()
        require(np.__version__==plan["fidelity"]["runtime"]["numpy"]
                and all(row["num_threads"]==1 for row in info if row["user_api"]=="blas"),
                "Expected pinned NumPy and one BLAS worker")
        if args.stage=="fixture":
            print(fixture(plan,geom))
        elif args.stage=="fit":
            fit(args.work,plan,geom)
        else:
            grade(args.work,plan,geom)


if __name__=="__main__":
    main()
