"""Prospective boundary support and distractor-dependence factorial."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib.util
import json
from math import cos, exp, fsum, log, pi, sin, sqrt
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
PIN = "94249fdc4d93a9ab3a1aa7a890e7344dca0d86d3538854f546da6dc76592eb9f"
REGIMES = ("iid", "markov")
NORMS = ("native", "virtual")
MAPPINGS = ((0, False), (4, False), (0, True), (4, True))
UNIFORM = 0.125


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_pin(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def inherited(path, plan):
    runner, spec = path/"markov_scale.py", path/"protocol.json"
    require(digest(runner)==plan["parent_runner_sha256"] and digest(spec)==plan["parent_protocol_sha256"],
            "E136 sources do not match the registered version")
    module = importlib.util.spec_from_file_location("frozen_e136", runner)
    ref = importlib.util.module_from_spec(module)
    module.loader.exec_module(ref)
    return ref, read(spec)


def address_table(codes, n):
    code = np.asarray(codes)
    paths = []
    for offset, reflect in MAPPINGS:
        t = 8*((code[:,0]+offset)%8)+code[:,1]
        if reflect:
            t = 63-t
        paths.append(np.repeat(t[None,:], n,axis=0))
    return np.concatenate(paths)


def geometry(ref, base, plan):
    n=plan["maps"]["streams_per_map"]
    known, held, corners, positions=ref.configuration(base)
    kt,ht=address_table(known,n),address_table(held,n)
    cross=np.array([h in (0,3,4,7) for h,l in held])
    edge=cross[None,:] & ((ht<=4)|(ht>=59))
    inside=cross[None,:] & ~edge
    require(len(kt)==len(ht)==48 and cross.sum()==8
            and (edge.sum(axis=1)==4).all() and (inside.sum(axis=1)==4).all()
            and (edge.sum(axis=0)[cross]==24).all(),
            "Registered code-placement crossing is not balanced")
    closed=kt[:,corners]
    require(np.array_equal(closed[...,0]-closed[...,1]+closed[...,2],np.repeat(ht[:,:,None],24,axis=2)),
            "A registered placement broke the exact direct rectangle identity")
    return known,held,corners,positions,kt,ht,edge,inside


def lattice(center,tau):
    a=np.exp(-(pi*pi)/tau)
    phase=2*pi*np.remainder(center,1.)
    rescale=sqrt(pi/tau)
    value=rescale*(1+2*a*np.cos(phase)+2*a**4*np.cos(2*phase))
    derivative=-4*pi*rescale*(a*np.sin(phase)+2*a**4*np.sin(2*phase))
    return value,derivative


def emission(center,match,tau,positions,normalizer,floor):
    delta=positions[None,None,:]-center[:,:,None]
    exponent=-tau*delta**2
    if normalizer=="native":
        scaled=np.exp(exponent-exponent.max(axis=-1,keepdims=True))
        weight=scaled/scaled.sum(axis=-1,keepdims=True)
        derivative=2*tau*weight*(delta-(weight*delta).sum(axis=-1,keepdims=True))
    else:
        require(normalizer=="virtual","Unknown normalization route")
        z,zprime=lattice(center,tau)
        weight=np.exp(exponent)/z[...,None]
        derivative=weight*(2*tau*delta-(zprime/z)[...,None])
    w, dw=weight[:,:,None,:],derivative[:,:,None,:]
    means=(w@match)[:,:,0]-UNIFORM*weight.sum(axis=-1,keepdims=True)
    slopes=(dw@match)[:,:,0]-UNIFORM*derivative.sum(axis=-1,keepdims=True)
    return UNIFORM+(1-floor)*means,(1-floor)*slopes


def objective(params,features,match,tau,positions,normalizer,base):
    cfg=base["reader"]
    mu=cfg["center_candidate_index"]+params@features.T
    probabilities, slopes=emission(mu,match,tau,positions,normalizer,cfg["uniform_label_floor_mass"])
    loss=-np.log(probabilities).mean(axis=(1,2))+cfg["adam"]["ridge"]*(params**2).sum(axis=1)
    gradient=-(slopes/probabilities).mean(axis=2)@features/len(features)+2*cfg["adam"]["ridge"]*params
    return loss,gradient


def exhaustive(center,tau,support):
    densities=[exp(-tau*(i-center)**2) for i in support]
    return fsum(densities),fsum(2*tau*(i-center)*g for i,g in zip(support,densities,strict=True))


def fixture(ref,base,plan,geom):
    known,_,_,positions,*_=geom
    cfg=plan["fidelity"]
    taus=base["reader"]["warm_tau"]
    floor=base["reader"]["uniform_label_floor_mass"]
    ridge=base["reader"]["adam"]["ridge"]
    support=range(cfg["exhaustive_support"][0],cfg["exhaustive_support"][1]+1)
    limit_relative,limit_derivative=0.,0.
    for tau in taus:
        for center in cfg["fixture_centers"]:
            z,dz=lattice(center,tau)
            expected,expected_derivative=exhaustive(center,tau,support)
            limit_relative=max(limit_relative,abs(float(z)-expected)/expected)
            limit_derivative=max(limit_derivative,abs(float(dz)-expected_derivative))
    require(limit_relative<cfg["partition_relative_tolerance"]
            and limit_derivative<cfg["partition_derivative_absolute_tolerance"],"Lattice partition fixture missed")

    rng=np.random.default_rng(plan["data_seeds"]["fixture"])
    params=rng.normal(0,.024,(2,15))
    # Add displacements to exercise both physical ends and non-compact centers.
    params[:,7:]+=np.linspace(-40,40,8)
    codes=[known[i] for i in (0,3,7,11,22,35)]
    features=ref.design(codes)
    mu=31.5+params@features.T
    match=rng.integers(0,2,(2,len(features),64,5)).astype(np.float64)
    match[:,:,:,0]=0
    gradient_error={}
    scalar_error={}
    for route in NORMS:
        worst,scalar=0.,0.
        for tau in taus:
            losses,analytic=objective(params,features,match,tau,positions,route,base)
            for a in range(len(params)):
                expected=[]
                for j,center in enumerate(mu[a]):
                    axis=support if route=="virtual" else range(64)
                    z,zprime=exhaustive(center,tau,axis)
                    for column in range(match.shape[-1]):
                        numerator=fsum(exp(-tau*(i-center)**2)*
                                       (float(match[a,j,i,column]) if 0<=i<64 else UNIFORM) for i in axis)
                        p=(1-floor)*numerator/z+floor*UNIFORM
                        require(0<p<=1,"Reference emission is invalid")
                        expected.append(-log(p))
                scalar=max(scalar,abs(losses[a]-(fsum(expected)/len(expected)+ridge*np.sum(params[a]**2))))
            for column in range(15):
                offset=np.zeros_like(params)
                offset[:,column]=1e-5
                up=objective(params+offset,features,match,tau,positions,route,base)[0]
                down=objective(params-offset,features,match,tau,positions,route,base)[0]
                worst=max(worst,float(np.max(abs((up-down)/2e-5-analytic[:,column]))))
        require(worst<cfg["max_gradient_finite_difference_error"] and scalar<cfg["max_exhaustive_loss_error"],
                "Generated objective or gradient missed the independent fixture")
        gradient_error[route]=worst
        scalar_error[route]=float(scalar)

    sign_rows=[]
    derivative_error=0.
    for tau in taus:
        for rho in (0.,.6):
            for noise in (0.,.15):
                for t in (0,4,59,63):
                    profile=(UNIFORM+(1-UNIFORM-noise)*rho**abs(positions-t))[None,None,:,None]
                    center=np.asarray([[float(t)]])
                    direction=-1 if t<31.5 else 1
                    values={}
                    for route in NORMS:
                        _,slope=emission(center,profile,tau,positions,route,floor)
                        upper=emission(center+.0001,profile,tau,positions,route,floor)[0]
                        lower=emission(center-.0001,profile,tau,positions,route,floor)[0]
                        derivative_error=max(derivative_error,float(np.abs(slope-(upper-lower)/.0002).max()))
                        values[route]=float(slope[0,0,0])*direction
                    require(values["native"]>0 and (values["virtual"]<0 if rho else abs(values["virtual"])<1e-12),
                            "Population mass gradient direction differs")
                    sign_rows.append({"tau":tau,"rho":rho,"noise":noise,"true_candidate_index":t,
                                     "outward_slopes":values})
    require(derivative_error<cfg["max_gradient_finite_difference_error"],
            "Population mass finite differences differ")
    return {"passes":True,"no_train_or_test_arrays_opened":True,
            "lattice_partition_relative_error":limit_relative,"lattice_derivative_absolute_error":limit_derivative,
            "exhaustive_loss_absolute_error":scalar_error,"analytic_gradient_finite_difference_error":gradient_error,
            "population_gradient_finite_difference_error":derivative_error,"population_mass_direction":sign_rows}


def inputs(plan,k,shots,seed_name):
    setting=plan["data_seeds"]
    rng=np.random.default_rng(setting[seed_name])
    innovations=rng.integers(0,8,(48,k,shots,64),dtype=np.uint8)
    dependent=innovations.copy()
    for i in range(1,64):
        retain=rng.random(innovations.shape[:-1])<.60
        dependent[...,i]=np.where(retain,dependent[...,i-1],innovations[...,i])
    return {"iid":innovations,"markov":dependent}


def train_inputs(ref,base,plan,geom):
    known,_,_,_,kt,*_=geom
    contexts=inputs(plan,len(known),base["data"]["train_examples_per_code"],"train_context")
    rng=np.random.default_rng(plan["data_seeds"]["train_corruption"])
    shape=contexts["iid"].shape[:-1]
    noise=rng.random(shape)<base["data"]["training_label_noise"]
    delta=rng.integers(1,8,shape,dtype=np.uint8)
    labels={}
    for regime,ctx in contexts.items():
        clean=ref.labels_at(ctx,kt)
        labels[regime]=np.where(noise,(clean+delta)%8,clean)
        require(np.array_equal(labels[regime]!=clean,noise),"Paired label noise differs")
    return contexts,labels


def fit_arm(init,features,match,plan,base,positions,normalizer,deadline):
    spec=base["reader"]["adam"]
    tau=np.repeat(base["reader"]["warm_tau"],base["reader"]["warm_lengths"])
    cfg=base["reader"]["checkpoint_steps"]
    params=init.copy()
    first=np.zeros_like(params)
    second=first.copy()
    records={}
    for step in range(spec["steps"]+1):
        width=tau[min(step,len(tau)-1)]
        loss,gradient=objective(params,features,match,width,positions,normalizer,base)
        require(np.isfinite(loss).all() and np.isfinite(gradient).all(),"Invalid rowwise NLL or gradient")
        if step in cfg:
            require(process_time()<=deadline,"One-worker fit budget elapsed")
            center=base["reader"]["center_candidate_index"]+params@features.T
            records[str(step)]={"tau":float(width),"mean_training_objective":float(loss.mean()),
                                "center_outside_fraction":float(((center<0)|(center>63)).mean()),
                                "parameter_sha256":array_pin(params)}
        if step==spec["steps"]:
            break
        t=step+1
        b1,b2=spec["beta1"],spec["beta2"]
        first=b1*first+(1-b1)*gradient
        second=b2*second+(1-b2)*gradient*gradient
        params-=spec["learning_rate"]*(first/(1-b1**t))/(np.sqrt(second/(1-b2**t))+spec["epsilon"])
    return params,records


def fit(work,ref,base,plan,geom):
    begin,cpu=perf_counter(),process_time()
    work.mkdir(mode=0o700)
    pre=fixture(ref,base,plan,geom)
    write(work/"preflight.json",pre | {"protocol_sha256":digest(PROTOCOL),"runner_sha256":digest(Path(__file__))})
    print("Independent exhaustive lattice, both NLL gradients, and all population signs passed.",flush=True)
    known,_,corners,positions,*_=geom
    contexts,labels=train_inputs(ref,base,plan,geom)
    init=np.random.default_rng(plan["data_seeds"]["initialization"]).normal(
        0,base["reader"]["adam"]["initial_sigma"],(48,15))
    arrays,traces={},{}
    for regime in REGIMES:
        local,held=ref.direct(contexts[regime],labels[regime],corners)
        arrays[f"{regime}_direct_known"]=local
        arrays[f"{regime}_direct_held"]=held
        match=np.ascontiguousarray((contexts[regime]==labels[regime][...,None]).transpose(0,1,3,2),dtype=np.float64)
        for route in NORMS:
            key=f"{regime}_{route}"
            arrays[key],traces[key]=fit_arm(init,ref.design(known),match,plan,base,positions,route,
                                           cpu+plan["runtime"]["fit_process_budget_seconds"])
            print("Completed matched arm",key,flush=True)
    private=work/"private-fits.npz"
    with private.open("xb") as stream:
        np.savez(stream,**arrays)
    write(work/"fit-seal.json",{"preflight_sha256":digest(work/"preflight.json"),
                               "runner_sha256":digest(Path(__file__)),"protocol_sha256":digest(PROTOCOL),
                               "test_contexts_generated":False,"same_initial_sha256":array_pin(init),
                               "fit_input_pins":{s:{"context":array_pin(contexts[s]),"observed":array_pin(labels[s])}
                                                 for s in REGIMES},
                               "array_pins":{n:array_pin(v) for n,v in arrays.items()},
                               "private_fit_sha256":digest(private),"traces":traces,
                               "wall_seconds":perf_counter()-begin,"process_seconds":process_time()-cpu,
                               "steps_per_fit":base["reader"]["adam"]["steps"]})
    print("All four fits and two direct comparators sealed before either test was generated.",flush=True)


def unseal(work,plan,base):
    seal=read(work/"fit-seal.json")
    pre=read(work/"preflight.json")
    require(pre["passes"] and pre["no_train_or_test_arrays_opened"]
            and pre["protocol_sha256"]==seal["protocol_sha256"]==digest(PROTOCOL)
            and pre["runner_sha256"]==seal["runner_sha256"]==digest(Path(__file__))
            and seal["preflight_sha256"]==digest(work/"preflight.json")
            and not seal["test_contexts_generated"]
            and seal["steps_per_fit"]==base["reader"]["adam"]["steps"]==1024,
            "Fit, preflight, or prospective source commitment differs")
    require(digest(work/"private-fits.npz")==seal["private_fit_sha256"],"Fit archive differs")
    with np.load(work/"private-fits.npz",allow_pickle=False) as file:
        arrays={key:file[key] for key in file.files}
    require({key:array_pin(value) for key,value in arrays.items()}==seal["array_pins"],
            "A fixed prediction or fitted array differs")
    for key,trace in seal["traces"].items():
        require(trace["0"]["parameter_sha256"]==seal["same_initial_sha256"]
                and trace["1024"]["parameter_sha256"]==seal["array_pins"][key],
                "Paired update or shared initialization differs")
    require(set(seal["traces"])=={f"{r}_{n}" for r in REGIMES for n in NORMS},
            "One registered fit is absent")
    return seal,arrays


def state(params,features):
    center=31.5+params@features.T
    return center,np.rint(center).astype(np.int64)


def rowmean(array,mask):
    return np.sum(array*mask,axis=1)/mask.sum(axis=1)


def report_geometry(c,preclip,truth):
    clipped=np.clip(preclip,0,63)
    exact=clipped==truth
    before=preclip==truth
    edge=(truth<=4)|(truth>=59)
    endpoints=(truth==0)|(truth==63)
    error=clipped-truth
    def subset(mask):
        return {"rows":int(mask.sum()),"clipped_exact":float(exact[mask].mean()),
                "unclipped_exact":float(before[mask].mean()),
                "outside_real_center_fraction":float(((c<0)|(c>63))[mask].mean()),
                "correct_only_after_clipping":int((exact[mask] & ~before[mask]).sum()),
                "outward_center_error":float(np.mean((np.sign(truth-31.5)*(c-truth))[mask]))}
    return {"clipped_exact":float(exact.mean()),"unclipped_exact":float(before.mean()),
            "clipped_all16":float(exact.all(axis=1).mean()),"unclipped_all16":float(before.all(axis=1).mean()),
            "correct_only_after_clipping":int((exact & ~before).sum()),
            "edge_band":subset(edge),"interior_band":subset(~edge),
            "terminal_endpoints":subset(endpoints) if endpoints.any() else None,
            "signed_clipped_error_near_neighbor":{str(v):int((error==v).sum()) for v in (-2,-1,0,1,2)},
            "signed_clipped_error_outside_two":int((abs(error)>2).sum())}


def scores(ref,base,ctx,truth,center,preclip,normalizer,positions):
    floor=base["reader"]["uniform_label_floor_mass"]
    selected=ref.labels_at(ctx,np.clip(preclip,0,63))
    hard=selected==truth
    if normalizer=="direct":
        p=(1-floor)*hard+floor/8
        nll=float(-np.log(p).mean())
        return {"hard_answer_exact":float(hard.mean()),"native_conditional_answer_nll":nll,
                "native_conditional_answer_ppl":float(np.exp(nll)),"common_native_nll":nll,
                "common_native_ppl":float(np.exp(nll))}
    raw,common=[],[]
    for offset in range(0,48,8):
        view=slice(offset,offset+8)
        match=np.ascontiguousarray((ctx[view]==truth[view,...,None]).transpose(0,1,3,2),dtype=np.float64)
        p=emission(center[view],match,.5,positions,normalizer,floor)[0]
        raw.append(float(-np.log(p).mean()))
        common.append(float(-np.log(emission(center[view],match,.5,positions,"native",floor)[0]).mean()))
    a,b=float(np.mean(raw)),float(np.mean(common))
    return {"hard_answer_exact":float(hard.mean()),"native_conditional_answer_nll":a,
            "native_conditional_answer_ppl":float(np.exp(a)),"common_native_nll":b,
            "common_native_ppl":float(np.exp(b))}


def grade(work,ref,base,plan,geom):
    require(not (work/"aggregate.json").exists() and not (work/"test-seal.json").exists(),
            "Held panel already opened and sealed")
    seal,arr=unseal(work,plan,base)
    known,held,corners,positions,kt,ht,edge,inside=geom
    training,observed=train_inputs(ref,base,plan,geom)
    for regime in REGIMES:
        require(seal["fit_input_pins"][regime]=={"context":array_pin(training[regime]),
                                                "observed":array_pin(observed[regime])},
                "Regenerated shared training contexts differ")
        direct=ref.direct(training[regime],observed[regime],corners)
        require(all(np.array_equal(n,arr[f"{regime}_direct_{which}"])
                    for n,which in zip(direct,("known","held"),strict=True)),"Direct fit regeneration differs")
    print("Verified all four fits and both direct completions; generating independent held rows.",flush=True)
    test=inputs(plan,len(held),base["data"]["test_examples_per_code"],"held_context")
    test_y={r:ref.labels_at(test[r],ht) for r in REGIMES}
    old_rows=set()
    for context in training.values():
        block={row.tobytes() for row in context.reshape(-1,64)}
        require(len(block)==context.size//64,"Repeat in one training generator")
        old_rows |=block
    for case in test.values():
        rows={x.tobytes() for x in case.reshape(-1,64)}
        require(len(rows)==case.size//64 and rows.isdisjoint(old_rows),"Held/training overlap or duplicate held rows")
    test_seal=work/"test-seal.json"
    write(test_seal,{"fit_seal_sha256":digest(work/"fit-seal.json"),"exact_train_held_nonoverlap":True,
                     "held_pins":{r:{"context":array_pin(test[r]),"labels":array_pin(test_y[r]),
                                    "rows":int(test[r].size//64)} for r in REGIMES}})
    d=plan["decisions"]["draws"]
    rng=np.random.default_rng(plan["data_seeds"]["bootstrap"])
    draws=np.concatenate([rng.integers(j*12,(j+1)*12,(d,12)) for j in range(4)],axis=1)
    def ci(x):
        return ref.interval(x,draws)
    side=np.sign(ht-31.5)
    outcomes={}
    interactions={}
    for regime in REGIMES:
        responses={}
        by_route={}
        native_scores={}
        for route in (*NORMS,"direct"):
            if route=="direct":
                ik,ih=(arr[f"{regime}_direct_{s}"] for s in ("known","held"))
                ck,ch=ik,ih
            else:
                p=arr[f"{regime}_{route}"]
                ck,ik=state(p,ref.design(known))
                ch,ih=state(p,ref.design(held))
            responses[route]=(ih==ht,np.clip(ih,0,63)==ht,side*(ch-ht))
            known_metrics=report_geometry(ck,ik,kt)
            held_metrics=report_geometry(ch,ih,ht)
            per_code=ref.simultaneous(responses[route][1].astype(float),draws,0,1)
            known_floor=known_metrics["clipped_exact"]>=.75
            held_floor=held_metrics["clipped_exact"]>=.90
            all_floor=held_metrics["clipped_all16"]>=.50
            worst=min(cell["point"] for cell in per_code)
            by_route[route]={"known":known_metrics,"held":held_metrics,"worst_held_code":worst,
                             "transfer_floors":{"known":known_floor,"held_macro":held_floor,"all16":all_floor,
                                                "worst_code":worst>=.75},
                             "code_rates":[{"high":code[0],"low":code[1],**cell}
                                           for code,cell in zip(held,per_code,strict=True)],
                             "held_answer_metrics":{rr:scores(ref,base,test[rr],test_y[rr],ch,ih,route,positions)
                                                    for rr in REGIMES}}
        native,virtual=(responses[route] for route in NORMS)
        change=virtual[0].astype(float)-native[0].astype(float)
        edge_gain=rowmean(change,edge)
        interior_gain=rowmean(change,inside)
        interactions[regime]=edge_gain-interior_gain
        ed,ins,inter=(ci(x) for x in (edge_gain,interior_gain,interactions[regime]))
        dirs={r:ci(rowmean(responses[r][2],edge)) for r in NORMS}
        dirs["virtual_minus_native"]=ci(rowmean(virtual[2]-native[2],edge))
        rescue=ed["point"]>=.10 and ed["paired95"][0]>0 and ins["paired95"][0]>=-.03
        mechanism=inter["paired95"][0]>0
        predicted_direction=dirs["native"]["paired95"][0]>0 and dirs["virtual_minus_native"]["paired95"][1]<0
        inward=dirs["virtual"]["paired95"][1]<0
        against={}
        for route in NORMS:
            one,two=responses[route][1],responses["direct"][1]
            exact=ci(one.all(axis=1).astype(int)-two.all(axis=1).astype(int))
            macro=ci(one.mean(axis=1)-two.mean(axis=1))
            against[route]={"all16":exact,"held_macro":macro,"noninferiority_passes":
                            exact["paired95"][0]>=-.10 and macro["paired95"][0]>=-.03}
        outcomes[regime]={"arms":by_route,"paired_virtual_minus_native":{
                        "edge_unclipped_exact":ed,"interior_unclipped_exact":ins,"edge_minus_interior":inter,
                        "left_physical_edge":ci(rowmean(change,edge & (ht<=4))),
                        "right_physical_edge":ci(rowmean(change,edge & (ht>=59))),
                        "map_conditional_mean_edge_gain":[float(edge_gain[j*12:(j+1)*12].mean()) for j in range(4)]},
                        "direction":dirs,"edge_rescue_passes":rescue,
                        "boundary_mechanism_interaction_passes":mechanism,
                        "fitted_center_direction_passes":predicted_direction,"residual_virtual_inward":inward,
                        "vs_direct":against}
    result={"protocol_sha256":digest(PROTOCOL),"fit_seal_sha256":digest(work/"fit-seal.json"),
            "test_seal_sha256":digest(test_seal),"four_balanced_maps":True,
            "matched_maps_by_stream":plan["maps"]["ordering"],"paired_streams":48,
            "conditions":outcomes,"markov_minus_iid_boundary_interaction":ci(interactions["markov"]-interactions["iid"])}
    write(work/"aggregate.json",result)
    print({r:{k:v for k,v in cell.items() if k.endswith("passes") or k=="residual_virtual_inward"}
           for r,cell in outcomes.items()},flush=True)


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","fit","test"))
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--work",type=Path)
    args=parser.parse_args()
    require(digest(PROTOCOL)==PIN,"Prospective protocol differs")
    plan=read(PROTOCOL)
    require(digest(HERE/"DESIGN.md")==plan["design_sha256"],"Approved design differs")
    ref,base=inherited(args.parent,plan)
    geom=geometry(ref,base,plan)
    with threadpool_limits(limits=1,user_api="blas"):
        require(np.__version__==plan["runtime"]["numpy"]
                and all(p["num_threads"]==1 for p in threadpool_info() if p["user_api"]=="blas"),
                "One pinned NumPy CPU worker required")
        if args.stage=="fixture":
            lift=fixture(ref,base,plan,geom)
            print({key:value for key,value in lift.items() if key!="population_mass_direction"})
        elif args.stage=="fit":
            fit(args.work,ref,base,plan,geom)
        else:
            grade(args.work,ref,base,plan,geom)


if __name__=="__main__":
    main()
