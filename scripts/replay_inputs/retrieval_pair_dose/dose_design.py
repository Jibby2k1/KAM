"""Frozen E420 source: equal marginals with different cross-edge doses."""
from hashlib import sha256
from itertools import product

import numpy as np

import design as e416

DOSES=(0,1,2,4,6)
TOY_DOSES=(0,1,2)
SEEDS=(420031,420047,420059,420071,420097)
TOY_SEED=420019
PROTOCOL_SOURCE_ROLES=("validation","within","cross")


def rows(spec,dose):
    budget=spec.diagonal_stop//2
    e416.require(type(dose) is int and 0<=dose<=budget//2,"unregistered symmetric cross-dose")
    return np.asarray([(a,i,b,(i+2*j)%spec.vertices,(i+2*j+1)%spec.vertices)
                       for a in (0,1) for i in range(spec.vertices)
                       for b,C in ((a,budget-dose),(1-a,dose)) for j in range(C)],dtype="<i8")


def exact_panel(codes,table):
    a,i,b,j,k=table.T
    q=codes.query[a,i]
    left,right=(codes.key[b,t] for t in (j,k))
    f,g=codes.factors
    regular=(q@f)*(left@g-right@g)
    delta=regular.sum(axis=-1)
    e416.require(np.all(delta!=0),"E420 exact tie stops without seed replacement")
    normalized=np.r_[np.ones(codes.spec.half,dtype=np.int64),-np.ones(codes.spec.half,dtype=np.int64)]
    alt=(q@(normalized[:,None]*f))*((left-right)@(normalized[:,None]*g))
    e416.require(np.array_equal(alt.sum(axis=-1),np.where(a==b,delta,-delta)),
                 "E420 alternate gauge failed independent integer check")
    return e416.Panel(q,left,right,a*codes.spec.vertices+i,table,delta)


def legal_layout(spec,doses):
    active={str(c):rows(spec,c) for c in doses}
    held={r:e416.cases(spec,r) for r in PROTOCOL_SOURCE_ROLES}
    roles={**active,**held}
    by_role={r:e416.edge_set(raw) for r,raw in roles.items()}
    e416.require(all(not by_role[a]&by_role[b] for a in active for b in held)
                 and all(not by_role[a]&by_role[b] for i,a in enumerate(held) for b in tuple(held)[i+1:]),
                 "E420 source faces an observed or shared (query,key) edge")
    prior_cross=None
    prior_same=None
    target=np.full(2*spec.vertices,spec.diagonal_stop,dtype=np.int64)
    result={}
    for c in doses:
        name=str(c)
        table=active[name]
        a,i,b,j,k=table.T
        cross=cross_edges(table)
        same=by_role[name]-cross
        group=a*spec.vertices+i
        count=np.bincount(group[a!=b],minlength=2*spec.vertices)
        e416.require(np.all(count==c)
                     and len(by_role[name])==2*len(table)
                     and all(np.array_equal(counts,target) for counts in e416.marginal_counts(table,spec))
                     and (prior_cross is None or prior_cross<=cross)
                     and (prior_same is None or same<=prior_same)
                     and np.all(((j-i)%spec.vertices)%2==0)
                     and np.all((k-j)%spec.vertices==1),
                     "E420 invalid nested edges or equal-exposure rule")
        prior_cross,prior_same=cross,same
        result[name]={"dose_cross_pairs_per_query":c,"pairs":len(table),
                 "views":2*len(table),"within_edges":len(same),"cross_edges":len(cross),
                 "ordered_case_sha256":e416.pin(table)}
    e416.require(len({r["pairs"] for r in result.values()})==1,"E420 changed pair budget")
    return {"fit":result,"fixed_distinct_query_atoms":spec.diagonal_stop,"fixed_distinct_key_atoms":spec.diagonal_stop,
            "held_and_dev_edges_disjoint_from_all_fits":True,"nested_cross_and_complementary_diagonal":True,
            "unnoised":True,
            "roles":{r:{"pairs":len(table),"ordered_case_sha256":e416.pin(table)} for r,table in held.items()}}


def cross_edges(table):
    return e416.edge_set(table[table[:,0]!=table[:,2]])


def exact_rank(block,cap):
    lower=e416.modular_rank(block)
    e416.require(lower<=cap,"E420 invalid modular rank lower bound")
    if lower==cap:
        return lower,"modular_lower_matches_structural_upper"
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix
    rank=DomainMatrix.from_list(block.tolist(),ZZ).rank() if len(block) else 0
    e416.require(lower<=rank<=cap,"E420 exact rational rank outside structural bounds")
    return int(rank),"exact_integer_domain_rank"


def certify_design(panel,spec):
    support=[]
    totals=0
    pair_types=panel.cases[:,(0,2)]
    all_features=panel.feature_matrix().reshape(-1,spec.dims,spec.dims)
    e416.require(np.isfinite(all_features).all(),"E420 invalid integer feature design")
    for a,b in product(range(2),repeat=2):
        member=(pair_types[:,0]==a)&(pair_types[:,1]==b)
        s=slice(spec.half*a,spec.half*(a+1))
        t=slice(spec.half*b,spec.half*(b+1))
        block=all_features[member,s,t].reshape(int(member.sum()),spec.half**2)
        e416.require(np.count_nonzero(all_features[member])==np.count_nonzero(block),
                     "E420 type design leaks into a distinct coordinate block")
        rank,witness=exact_rank(block,min(len(block),spec.half**2))
        support.append({"types":[a,b],"rows":len(block),"rank":rank,"method":witness})
        totals+=rank
    e416.require(totals<=spec.dims**2,"E420 total block rank outside bounds")
    return {"exact_real_score_design_rank":totals,"full_dimension":spec.dims**2,"blocks":support,
            "rank_components_live_on_disjoint_coordinate_blocks":True}


def prepare(spec,seeds,doses):
    shape=legal_layout(spec,doses)
    e416.require(not set(seeds)&set(e416.SEEDS) and len(set(seeds))==len(seeds),
                 "E420 seeds not fresh or distinct")
    staged={}
    receipts={}
    for seed in seeds:
        c=e416.codebook(seed,spec)
        d=e416.panel(c,"validation")
        X={dose:exact_panel(c,rows(spec,dose)) for dose in doses}
        e416.require(np.array_equal(X[0].targets("canonical"),X[0].targets("half_flip"))
                    and np.array_equal(d.targets("canonical"),d.targets("half_flip")),
                    "E420 blocked gauge visible in diagonal training or validation")
        receipts[str(seed)]={"query_codebook_sha256":e416.pin(c.query),"key_codebook_sha256":e416.pin(c.key),
             "integer_teacher_factor_sha256":[e416.pin(f) for f in c.factors],
             "diagonal_validation_design_sha256":e416.pin(d.feature_matrix()),
             "diagonal_validation_integer_margin_sha256":e416.pin(d.raw_delta),
             "fit":{str(dose):{
                "fit_raw_design_sha256":e416.pin(p.feature_matrix()),
                "fit_integer_margin_pair_sha256":{g:e416.pin(p.targets(g)) for g in e416.GAUGES},
                **certify_design(p,spec)} for dose,p in X.items()},
             "no_assessment_data_built":True,"blocked_and_dev_gauge_blind":True}
        staged[seed]=(c,X,d)
    shared=[dose for dose in doses if all(
        receipts[str(s)]["fit"][str(dose)]["exact_real_score_design_rank"]==spec.dims**2 for s in seeds)]
    first=min(shared) if shared else None
    e416.require(all(rec["fit"]["0"]["exact_real_score_design_rank"]==2*spec.half**2 for rec in receipts.values()),
                 "E420 exact blocked codomain lost diagonal rank")
    return staged,{"shape":shape,"per_seed_source":receipts,"first_all_seed_full_design_rank_dose":first}
