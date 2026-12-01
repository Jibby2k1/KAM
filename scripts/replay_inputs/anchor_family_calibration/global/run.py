"""Calibrate an exact angular decision by independent family maxima."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np


MODES=("exchangeable","severity_times_1_8","unobserved_query_anchor_sign_change_20_percent_of_families")
METHODS=("pooled_rows","one_row_per_family","family_max")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path, expected):
    assert digest(path)==expected
    spec=importlib.util.spec_from_file_location("fixed_anchor_geometry",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data(seed,block,groups,views,width,mode,geometry):
    rng=np.random.default_rng(seed*101+block)
    shape=(groups,views)
    n=groups*views
    q_axis=geometry.unit(rng,n,width)
    k_axis=geometry.unit(rng,n,width)
    noises=[geometry.unit(rng,n,width) for _ in range(2)]
    q_orth=noises[0]-geometry.dot(q_axis,noises[0])[:,None]*q_axis
    k_orth=noises[1]-geometry.dot(k_axis,noises[1])[:,None]*k_axis
    sa,sb=(rng.choice([-1.,1.],size=n) for _ in range(2))
    q=sa[:,None]*q_axis+.8*q_orth/geometry.norm(q_orth)[:,None]
    difference=2*sb[:,None]*k_axis+1.6*k_orth/geometry.norm(k_orth)[:,None]
    true=(q,q_axis,difference,k_axis)
    assert np.max(np.abs(geometry.dot(q,q_axis)-sa))<1e-11
    assert np.max(np.abs(geometry.dot(difference,k_axis)-2*sb))<1e-11
    severity=rng.lognormal(mean=np.log(.31),sigma=.38,size=groups)
    severity*=1.8 if mode==MODES[1] else 1
    view_scale=(severity[:,None]*rng.uniform(.65,1.35,size=shape)).reshape(-1)
    factors=(1.,.75,1.4,.75)
    noise=tuple(view_scale[:,None]*factor*geometry.unit(rng,n,width) for factor in factors)
    if mode==MODES[2]:
        damaged=np.repeat(rng.random(groups)<.20,views)
        noise[1][damaged]-=2*q_axis[damaged]
    observed=tuple(base+err for base,err in zip(true,noise))
    standardized=np.max(np.stack([geometry.norm(value-base)/weight
                                   for value,base,weight in zip(observed,true,factors)]),axis=0).reshape(shape)
    return observed,sa*sb,standardized


def cutoff(vector, error_percent):
    ordered=np.sort(vector.reshape(-1))
    n=len(ordered)
    rank=((n+1)*(100-error_percent)+99)//100
    assert 1<=rank<=n
    return dict(radius=float(ordered[rank-1]),rank=rank,calibration_count=n,
                maximum_exchangeable_rank_miss=(n+1-rank)/(n+1))


def calibration(plan,geometry,output):
    result=[]
    for seed in plan["seeds"]:
        _,_,need=data(seed,1,plan["calibration_families"],plan["views_per_family"],plan["width"],MODES[0],geometry)
        scopes=dict(pooled_rows=need,one_row_per_family=need[:,0],family_max=need.max(axis=1))
        result.append(dict(seed=seed,calibrations={str(percent):{
                           method:cutoff(values,percent) for method,values in scopes.items()}
                           for percent in plan["error_rates_percent"]}))
    with output.open("x") as handle:
        handle.write(json.dumps(result,sort_keys=True,indent=2)+"\n")


def score_panel(observed, truth, requirement, radius, geometry):
    q,a,d,b=observed
    q_sign,_,q_pass,*_=geometry.certificates(q,a,radius,.75*radius)
    d_sign,_,d_pass,*_=geometry.certificates(d,b,1.4*radius,.75*radius)
    true=(q_sign*d_sign*truth)>1e-11
    accepted=(q_pass&d_pass).reshape(requirement.shape)
    correct=true.reshape(requirement.shape)
    within=requirement<=radius+1e-11
    mistaken=accepted&~correct
    assert not np.any(mistaken&within)
    return dict(families=len(within),views=within.size,
                rows_contained=int(within.sum()),families_all_contained=int(within.all(axis=1).sum()),
                accepted_views=int(accepted.sum()),families_all_certified=int(accepted.all(axis=1).sum()),
                mistakes=int(mistaken.sum()),families_with_certified_mistake=int(mistaken.any(axis=1).sum()),
                naive_correct=int(correct.sum()))


def main(output,seal,fixture):
    work=Path(__file__).resolve().parent
    plan_file=work/"protocol.json"
    lock_file=work/"lock.json"
    lock=json.loads(lock_file.read_bytes())
    assert lock["code_sha256"]==digest(Path(__file__)) and lock["protocol_sha256"]==digest(plan_file)
    geometry=load_module(fixture,lock["fixture_sha256"])
    plan=json.loads(plan_file.read_bytes())
    calibration(plan,geometry,seal)
    frozen=json.loads(seal.read_bytes())
    rows=[]
    for record in frozen:
        seed=record["seed"]
        for index,mode in enumerate(MODES,2):
            panel=data(seed,index,plan["heldout_families"],plan["views_per_family"],plan["width"],mode,geometry)
            for percent,thresholds in record["calibrations"].items():
                for method,scope in thresholds.items():
                    rows.append(dict(seed=seed,mode=mode,pct=int(percent),method=method,
                                     **score_panel(*panel,scope["radius"],geometry)))
    summaries=[]
    for mode,rate,method in itertools.product(MODES,plan["error_rates_percent"],METHODS):
        cells=[x for x in rows if (x["mode"],x["pct"],x["method"])==(mode,rate,method)]
        fields=("families","views","rows_contained","families_all_contained","accepted_views","families_all_certified",
                "mistakes","families_with_certified_mistake","naive_correct")
        totals={k:sum(x[k] for x in cells) for k in fields}
        summaries.append(dict(mode=mode,rate=rate,method=method,**totals))
    primary={x["method"]:x for x in summaries if (x["mode"],x["rate"])==(MODES[0],5)}
    family,pooled=(primary[m] for m in ("family_max","pooled_rows"))
    n=family["families"]
    passed=(family["families_all_contained"]/n>=.92
            and (family["families_all_contained"]-pooled["families_all_contained"])/n>=.08)
    result=dict(lock_sha256=digest(lock_file),thresholds_sha256=digest(seal),rows=rows,summaries=summaries,
                registered_gate=passed,zero_mistakes_inside_contained_radii=True)
    with output.open("x") as handle:
        handle.write(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"gate":passed,"five_percent":[x for x in summaries if x["rate"]==5]},sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("threshold_seal",type=Path)
    parser.add_argument("fixture",type=Path)
    args=parser.parse_args()
    main(args.output,args.threshold_seal,args.fixture)
