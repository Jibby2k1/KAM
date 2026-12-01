"""Compare direct and sharp angular certificates for uncertain anchor inner products."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


TOL=1e-11


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(x):
    return np.linalg.norm(x,axis=-1)


def dot(x,y):
    return np.einsum("ij,ij->i",x,y)


def unit(rng,count,width):
    x=rng.normal(size=(count,width))
    return x / norm(x)[:,None]


def observations(seed,width,eps,count,mode):
    generator=np.random.default_rng(seed*101+width)
    q_anchor=unit(generator,count,width)
    k_anchor=unit(generator,count,width)
    noise_q=unit(generator,count,width)
    noise_k=unit(generator,count,width)
    q_noise=noise_q-dot(noise_q,q_anchor)[:,None]*q_anchor
    k_noise=noise_k-dot(noise_k,k_anchor)[:,None]*k_anchor
    s,t=(generator.choice([-1.,1.],size=count) for _ in range(2))
    q=s[:,None]*q_anchor+.8*q_noise/norm(q_noise)[:,None]
    d=2*t[:,None]*k_anchor+1.6*k_noise/norm(k_noise)[:,None]
    assert np.max(np.abs(dot(q,q_anchor)-s))<TOL
    assert np.max(np.abs(dot(d,k_anchor)-2*t))<TOL
    query_r, anchor_q_r, individual_k_r, anchor_k_r=eps,.75*eps,.7*eps,.75*eps
    common_k_r=2.5*eps if mode=="shared_key_noise" else 0.
    common=common_k_r*unit(generator,count,width)
    rq=query_r*unit(generator,count,width)
    ra=anchor_q_r*unit(generator,count,width)
    lhs=individual_k_r*unit(generator,count,width)
    rhs=individual_k_r*unit(generator,count,width)
    rb=anchor_k_r*unit(generator,count,width)
    if mode=="axis_adverse":
        rq=-query_r*s[:,None]*q_anchor
        ra=-anchor_q_r*q/norm(q)[:,None]*s[:,None]
        lhs=-individual_k_r*t[:,None]*k_anchor
        rhs=-lhs
        rb=-anchor_k_r*d/norm(d)[:,None]*t[:,None]
    kplus=d/2+common+lhs
    kminus=-d/2+common+rhs
    observed_d=kplus-kminus
    assert np.max(np.abs(observed_d-(d+lhs-rhs)))<TOL
    bounds=dict(query=query_r,query_anchor=anchor_q_r,paired_key=2*individual_k_r,
               independent_key=2*(individual_k_r+common_k_r),key_anchor=anchor_k_r)
    assert np.max(norm(observed_d-d))<=bounds["paired_key"]+TOL
    return q+rq,q_anchor+ra,observed_d,k_anchor+rb,s,t,bounds


def certificates(x,a,r_x,r_a):
    product=dot(x,a)
    nx=norm(x)
    na=norm(a)
    error=nx*r_a+na*r_x+r_x*r_a
    cauchy=np.abs(product)>error+TOL
    has_nonzero=(nx>r_x)&(na>r_a)
    cosines=np.abs(product)/(nx*na)
    angle_margin=np.arcsin(np.clip(cosines,0.,1.))
    caps=(np.arcsin(np.minimum(1.,r_x/nx)),np.arcsin(np.minimum(1.,r_a/na)))
    spacing=(angle_margin-caps[0]-caps[1])
    angular=has_nonzero&(spacing>TOL)
    assert np.all(~cauchy|angular)
    return product,cauchy,angular,nx,na,caps


def tie_witness(x,a,r_x,r_a):
    norm_x=np.linalg.norm(x)
    norm_a=np.linalg.norm(a)
    if r_x>=norm_x:
        return np.zeros_like(x),a
    if r_a>=norm_a:
        return x,np.zeros_like(a)
    u=x/norm_x
    sign=1 if x@a>=0 else -1
    a=sign*a
    value=a/norm_a
    parallel=float(np.clip(u@value,0,1))
    v=value-parallel*u
    if np.linalg.norm(v)<TOL:
        v=np.zeros_like(u)
        v[np.argmin(np.abs(u))]=1.
        v-=u*(u@v)
    v=v/np.linalg.norm(v)
    angle=np.arccos(parallel)
    needed=np.pi/2-angle
    radius_x=np.arcsin(min(1.,r_x/norm_x))
    radius_a=np.arcsin(min(1.,r_a/norm_a))
    turn_x=min(needed,radius_x)
    turn_a=needed-turn_x
    assert turn_a<=radius_a+10*TOL
    x_new=norm_x*np.cos(turn_x)*(np.cos(turn_x)*u-np.sin(turn_x)*v)
    a_new=norm_a*np.cos(turn_a)*(np.cos(angle+turn_a)*u+np.sin(angle+turn_a)*v)
    return x_new,sign*a_new


def audit_witness(x,a,r_x,r_a,case):
    prod,straight,angle,*_=case
    selected=np.flatnonzero(~angle)[:16]
    for i in selected:
        new_x,new_a=tie_witness(x[i],a[i],r_x,r_a)
        assert abs(new_x@new_a)<5e-9
        assert np.linalg.norm(new_x-x[i])<=r_x+5e-9
        assert np.linalg.norm(new_a-a[i])<=r_a+5e-9
    return len(selected)


def run(seed,width,eps,count,mode):
    q,a,d,b,y,v,r=observations(seed,width,eps,count,mode)
    q_case=certificates(q,a,r["query"],r["query_anchor"])
    key_shared=certificates(d,b,r["paired_key"],r["key_anchor"])
    key_indep=certificates(d,b,r["independent_key"],r["key_anchor"])
    true=y*v
    predicted=q_case[0]*key_shared[0]
    success=true*predicted>TOL
    endpoints={
      "cauchy_independent":q_case[1]&key_indep[1],
      "cauchy_shared":q_case[1]&key_shared[1],
      "angular_independent":q_case[2]&key_indep[2],
      "angular_shared":q_case[2]&key_shared[2],
    }
    assert np.all(~endpoints["angular_independent"]|endpoints["angular_shared"])
    assert np.all([np.all(~accept|success) for accept in endpoints.values()])
    witnesses=audit_witness(q,a,r["query"],r["query_anchor"],q_case)
    witnesses+=audit_witness(d,b,r["paired_key"],r["key_anchor"],key_shared)
    witnesses+=audit_witness(d,b,r["independent_key"],r["key_anchor"],key_indep)
    return dict(seed=seed,width=width,epsilon=eps,mode=mode,queries=count,
                accepted={name:int(accept.sum()) for name,accept in endpoints.items()},
                verified_tie_witnesses=witnesses,naive_correct=int(success.sum()))


def main(output):
    root=Path(__file__).resolve().parent
    plan_path=root/"protocol.json"
    lock_path=root/"lock.json"
    lock=json.loads(lock_path.read_bytes())
    assert digest(plan_path)==lock["protocol_sha256"] and digest(Path(__file__))==lock["runner_sha256"]
    plan=json.loads(plan_path.read_bytes())
    rows=[run(seed,width,eps,plan["rows_per_cell"],mode) for seed,width,eps,mode in
          itertools.product(plan["seeds"],plan["dimensions"],plan["epsilon"],plan["modes"])]
    selected={mode:[x for x in rows if (x["width"],x["epsilon"],x["mode"])==(16,.4,mode)] for mode in plan["modes"]}
    primary={}
    for mode, section in selected.items():
        total=sum(x["queries"] for x in section)
        primary[mode]={name:sum(x["accepted"][name] for x in section)/total for name in rows[0]["accepted"]}
        primary[mode]["naive_accuracy"]=sum(r["naive_correct"] for r in section)/total
    pass_gate=primary["isotropic"]["angular_shared"]-primary["isotropic"]["cauchy_shared"]>=.10
    receipt=dict(rows=rows,primary=primary,passed=bool(pass_gate),lock_sha256=digest(lock_path),
                 total_queries=sum(x["queries"] for x in rows),
                 tie_witnesses=sum(x["verified_tie_witnesses"] for x in rows))
    with output.open("x") as handle:
        handle.write(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({name:receipt[name] for name in ("primary","passed","total_queries","tie_witnesses")},sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
