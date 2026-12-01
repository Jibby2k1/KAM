"""Estimate per-presentation geometry noise with independent repeated observations."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np


METHODS=("global","two_observations","four_observations")
MODES=("nominal","severity_times_1_8","shared_query_anchor_identity_error")
ROLE_WEIGHTS=np.array([1.,.75,1.4,.75])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(path, expected):
    assert digest(path)==expected
    module_spec=importlib.util.spec_from_file_location("angle_ref",path)
    module=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def generate(seed,block,families,views,width,replicates,ref):
    generator=np.random.default_rng(71*seed+block)
    count=families*views
    u=ref.unit(generator,count,width)
    v=ref.unit(generator,count,width)
    q_r=ref.unit(generator,count,width)
    d_r=ref.unit(generator,count,width)
    q_r-=ref.dot(q_r,u)[:,None]*u
    d_r-=ref.dot(d_r,v)[:,None]*v
    y=generator.choice([-1.0,1.0],size=count)
    z=generator.choice([-1.0,1.0],size=count)
    q=y[:,None]*u + .8*q_r/ref.norm(q_r)[:,None]
    d=2*z[:,None]*v + 1.6*d_r/ref.norm(d_r)[:,None]
    base=np.stack((q,u,d,v),axis=1)
    scale=generator.lognormal(mean=np.log(.31),sigma=.38,size=families)
    radius=(scale[:,None]*generator.uniform(.65,1.35,size=(families,views))).ravel()
    noise=generator.normal(size=(replicates,count,4,width))
    noise/=np.linalg.norm(noise,axis=-1,keepdims=True)
    noise*=radius[None,:,None,None]*ROLE_WEIGHTS[None,None,:,None]
    flip=np.repeat(generator.random(families)<.20,views)
    return base, noise, y*z, flip


def panel(base,errors,flip,method):
    observed=base[None]+errors
    if flip is not None:
        observed[:,flip,1,:]-=2*base[None,flip,1,:]
    primary=observed[0]
    need=np.max(np.linalg.norm(primary-base,axis=-1)/ROLE_WEIGHTS,axis=1)
    if method=="global":
        proxy=np.ones(len(need))
    else:
        sample=observed[:2] if method=="two_observations" else observed
        centered=sample-sample.mean(axis=0,keepdims=True)
        per_role=np.sum(centered**2,axis=(0,3))/(len(sample)-1)
        proxy=np.sqrt(np.mean(per_role/(ROLE_WEIGHTS**2),axis=1))
        assert np.min(proxy)>1e-8
    return primary,need,proxy


def calibrate(plan,ref,path):
    frozen=[]
    ranked=((plan["families_calibration"]+1)*(100-plan["alpha_percent"])+99)//100
    for seed in plan["seeds"]:
        base,errors,_,_=generate(seed,1,plan["families_calibration"],plan["views_per_family"],plan["dimensions"],plan["replicates"],ref)
        record={"seed":seed,"rank":ranked,"scales":{}}
        for method in METHODS:
            _,need,proxy=panel(base,errors,None,method)
            required=(need/proxy).reshape(-1,plan["views_per_family"]).max(axis=1)
            record["scales"][method]=float(np.sort(required)[ranked-1])
        frozen.append(record)
    with path.open("x") as handle:
        handle.write(json.dumps(frozen,indent=2,sort_keys=True)+"\n")


def decide(observations,need,proxy,ranked,y,views,ref):
    radius=proxy*ranked
    q,a,d,b=observations.transpose(1,0,2)
    query,_,allowed_q,*_=ref.certificates(q,a,radius,.75*radius)
    key,_,allowed_d,*_=ref.certificates(d,b,1.4*radius,.75*radius)
    accepted=(allowed_q&allowed_d).reshape(-1,views)
    contained=(need<=radius+1e-11).reshape(-1,views)
    correct=(query*key*y>1e-11).reshape(-1,views)
    errors=accepted&~correct
    assert not np.any(errors&contained)
    return dict(families=len(accepted),views=accepted.size,family_contained=int(contained.all(axis=1).sum()),
                rows_contained=int(contained.sum()),accepted=int(accepted.sum()),
                family_all_accepted=int(accepted.all(axis=1).sum()),incorrect_accepted=int(errors.sum()),
                family_with_any_error=int(errors.any(axis=1).sum()),nominally_correct=int(correct.sum()),
                mean_radius=float(radius.mean()))


def main(out,seal,fixture):
    work=Path(__file__).resolve().parent
    protocol=work/"protocol.json"
    lock=work/"lock.json"
    pins=json.loads(lock.read_bytes())
    assert pins["protocol_sha256"]==digest(protocol) and pins["run_sha256"]==digest(Path(__file__))
    plan=json.loads(protocol.read_bytes())
    ref=load_reference(fixture,pins["fixture_sha256"])
    calibrate(plan,ref,seal)
    models=json.loads(seal.read_bytes())
    values=[]
    for record in models:
        seed=record["seed"]
        base,noise,truth,flip=generate(seed,2,plan["families_heldout"],plan["views_per_family"],plan["dimensions"],plan["replicates"],ref)
        for method in METHODS:
            baseline=None
            for mode in MODES:
                raw_noise=noise*1.8 if mode==MODES[1] else noise
                obs,need,proxy=panel(base,raw_noise,flip if mode==MODES[2] else None,method)
                if mode==MODES[0]:
                    baseline=need/proxy
                if mode==MODES[1] and method!="global":
                    assert np.max(np.abs(need/proxy-baseline))<1e-10
                metrics=decide(obs,need,proxy,record["scales"][method],truth,plan["views_per_family"],ref)
                values.append(dict(seed=seed,method=method,mode=mode,**metrics))
    aggregate=[]
    for method,mode in itertools.product(METHODS,MODES):
        rows=[r for r in values if r["method"]==method and r["mode"]==mode]
        total={k:sum(r[k] for r in rows) for k in rows[0] if k not in ("seed","method","mode","mean_radius")}
        aggregate.append(dict(method=method,mode=mode,**total))
    a,b=(next(r for r in aggregate if r["method"]==name and r["mode"]==MODES[0])
         for name in ("global","four_observations"))
    passed=(b["family_contained"]/b["families"]>=.92 and (b["accepted"]-a["accepted"])/b["views"]>=.25)
    result=dict(protocol=plan["protocol"],lock_sha256=digest(lock),calibration_sha256=digest(seal),
                records=values,aggregate=aggregate,primary_passed=passed,
                within_bounds_certified_errors=0)
    with out.open("x") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"passed":passed,"aggregate":aggregate},sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("seal",type=Path)
    parser.add_argument("fixture",type=Path)
    a=parser.parse_args()
    main(a.output,a.seal,a.fixture)
