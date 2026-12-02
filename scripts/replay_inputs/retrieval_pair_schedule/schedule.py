"""E422 unlabeled vertex draws, block conditioning and fixed scheduling."""
from itertools import product
from time import perf_counter_ns

import numpy as np

import design

SEEDS=(422031,422047,422059,422071,422097)
TOY_SEED=422019
RHOS=.01
UNIFORM_REPLICATES=4
TIMING_REPEATS=13
SCHEDULES=("logdet","uniform0","uniform1","uniform2","uniform3","fixed_zero")


def vertices(seed,spec):
    """Only draw the two visible codebooks. Teacher factors and signs do not exist."""
    gen=np.random.Generator(np.random.PCG64(seed))
    spaces=[]
    for _ in range(2):
        z=np.zeros((2,spec.vertices,spec.dims),dtype="<i8")
        for t in (0,1):
            z[t,:,t*spec.half:(t+1)*spec.half]=gen.integers(
                -design.FEATURE_SCALE,design.FEATURE_SCALE+1,(spec.vertices,spec.half))
        x=z.reshape(-1,spec.dims)
        design.require(np.all((x!=0).any(axis=1)) and len(np.unique(x,axis=0))==len(x),
                       "E422 repeated or degenerate raw q/key code")
        spaces.append(z)
    return tuple(spaces)


def offsets(spec):
    return tuple(range(0,spec.diagonal_stop//2,2))


def room(types,per_type,selected):
    """Chronological diagonal pairs, followed by the paired schedule's cross block."""
    cases=[]
    for side in (0,1):
        for q in range(types.vertices):
            within=tuple((side,2*i) for i in range(per_type-1))
            other=((1-side,selected[side]),)
            for b,t in within+other:
                cases.append((side,q,b,(q+t)%types.vertices,(q+t+1)%types.vertices))
    return np.asarray(cases,dtype="<i8")


def fit_design_blocks(q,k,spec):
    records={}
    for a in (0,1):
        b=1-a
        i=np.arange(spec.vertices)
        left=slice(a*spec.half,(a+1)*spec.half)
        right=slice(b*spec.half,(b+1)*spec.half)
        qd=q[a,:,left]
        part={}
        for t in offsets(spec):
            diff=k[b,(i+t)%spec.vertices,right]-k[b,(i+t+1)%spec.vertices,right]
            D=(qd[:,:,None]*diff[:,None,:]).reshape(spec.vertices,spec.half**2)
            part[t]=D
        records[a]=part
    return records


def gram(raw):
    x=raw.astype(np.float64)/(design.FEATURE_SCALE**2)
    return (x.T@x)/len(raw)


def measure_score(X):
    matrix=gram(X)+RHOS*np.eye(X.shape[1],dtype=np.float64)
    sign,logd=np.linalg.slogdet(matrix)
    design.require(sign==1 and np.isfinite(logd),"E422 nonpositive exact ridge objective")
    return float(logd)


def logdet(blocks):
    scores={a:{t:measure_score(X) for t,X in group.items()} for a,group in blocks.items()}
    choices=tuple(min(s,key=lambda i:(-s[i],i)) for s in scores.values())
    return choices,scores


def uniform(spec,seed):
    pool=tuple(product(offsets(spec),repeat=2))
    gen=np.random.Generator(np.random.PCG64(np.random.SeedSequence([422199,seed])))
    indices=gen.choice(len(pool),size=UNIFORM_REPLICATES,replace=False)
    return tuple(pool[i] for i in indices)


def fixed(spec):
    return (0,0)


def diagnostics(X,known_logdet):
    e=design.modular_rank(X)
    design.require(e==X.shape[1],"E422 admissible cross comparison block lacks exact full rank")
    G=gram(X)
    signed_flip=np.where(np.arange(len(X))%2==0,1.,-1.)
    y=signed_flip[:,None]*X.astype(np.float64)/(design.FEATURE_SCALE**2)
    design.require(np.array_equal(G,(y.T@y)/len(y)),
                   "E422 Gram must be invariant to label/presentation orientation")
    spec=np.linalg.eigvalsh(G)
    design.require(spec[0]>0.,"E422 regularized logdet uses invalid Gram diagnostic")
    return {"rank_mod_65537_and_exact_cap":e,"regularized_logdet":known_logdet,
            "minimum_gram_eigenvalue":float(spec[0]),"maximum_gram_eigenvalue":float(spec[-1]),
            "raw_spectral_condition_number":float(np.sqrt(spec[-1]/spec[0])),
            "Gram_trace":float(np.trace(G)),"oriented_row_sign_invariance_checked":True,
            "unsigned_integer_block_sha256":design.pin(X)}


def validate_table(q,k,spec,chosen):
    roster=room(spec,spec.diagonal_stop//2,chosen)
    a,i,b,j,l=roster.T
    lhs=(a!=b)
    query_index=a*spec.vertices+i
    u,v=design.marginal_counts(roster,spec)
    supply=np.full(2*spec.vertices,spec.diagonal_stop,dtype=np.int64)
    design.require(np.array_equal(u,supply) and np.array_equal(v,supply)
                   and len(design.edge_set(roster))==2*len(roster)
                   and np.all(np.bincount(query_index[lhs],minlength=2*spec.vertices)==1),
                   "E422 unmatched q/key margins or exact candidate budgets")
    edges=design.edge_set(roster)
    design.require(all(not edges&design.edge_set(design.cases(spec,r)) for r in ("validation","within","cross")),
                   "E422 fitted and held/diagonal-dev role edge overlap")
    diag=[]
    for t in (0,1):
        use=(a==t)&~lhs
        s=slice(t*spec.half,(t+1)*spec.half)
        qx=q[a[use],i[use],s]
        kx=k[b[use],j[use],s]-k[b[use],l[use],s]
        raw=(qx[:,:,None]*kx[:,None,:]).reshape(int(use.sum()),spec.half**2)
        rank=design.modular_rank(raw)
        design.require(rank==spec.half**2,"E422 fixed diagonal type design is rank-deficient")
        diag.append({"type":t,"rank_mod_and_support_bound":rank,"unsigned_design_sha256":design.pin(raw)})
    return {"layout_sha256":design.pin(roster),"training_pairs":len(roster),"mirrored_rows":2*len(roster),
            "fixed_atoms_per_query_and_key":int(u[0]),"cross_pairs_per_query":1,
            "held_and_validation_edges_disjoint":True,"diagonal_blocks":diag,
            "total_exact_design_rank":4*spec.half**2}


def all_elapsed(blocks,spec,seed):
    predict=(("logdet",lambda:logdet(blocks)),("four_uniform",lambda:uniform(spec,seed)),
             ("fixed_zero",lambda:fixed(spec)))
    timings={}
    for arm,fn in predict:
        expected=fn()
        elapsed=[]
        for _ in range(TIMING_REPEATS):
            t=perf_counter_ns()
            again=fn()
            elapsed.append(perf_counter_ns()-t)
            design.require(again==expected,"E422 nondeterministic data-blind selection")
        timings[arm]={"warmed_wall_ns":elapsed,"median_wall_ns":int(np.median(elapsed))}
    return timings


def choose_source(seed,spec,warm_timing=False):
    q,k=vertices(seed,spec)
    blocks=fit_design_blocks(q,k,spec)
    best,values=logdet(blocks)
    combos=tuple(product(offsets(spec),repeat=2))
    fixed_choice=fixed(spec)
    compare=uniform(spec,seed)
    winner=min(combos,key=lambda x:(-(values[0][x[0]]+values[1][x[1]]),x))
    design.require(best==winner,"E422 independent Cartesian score optimum mismatch")
    schedule=dict(zip(SCHEDULES,(best,*compare,fixed_choice),strict=True))
    all_diags={str(a):{str(t):diagnostics(X,values[a][t]) for t,X in group.items() }
               for a,group in blocks.items()}
    metrics={}
    fixed_diag=None
    for name,chosen in schedule.items():
        check=validate_table(q,k,spec,chosen)
        if fixed_diag is None:
            fixed_diag=check["diagonal_blocks"]
        design.require(fixed_diag==check["diagonal_blocks"],"E422 changed fixed same-type training deck")
        diag=[all_diags[str(a)][str(t)] for a,t in enumerate(chosen)]
        metrics[name]={**check,"selected_start_offsets":list(chosen),
           "sum_two_cross_logdet":sum(v["regularized_logdet"] for v in diag),
           "minimum_cross_gram_eigenvalue":min(v["minimum_gram_eigenvalue"] for v in diag),
           "worst_cross_block_spectral_condition_number":max(v["raw_spectral_condition_number"] for v in diag)}
    result={"raw_query_codebook_sha256":design.pin(q),"raw_key_codebook_sha256":design.pin(k),
          "directions":["type0_to_type1","type1_to_type0"],"all_allowed_cross_blocks":all_diags,
          "all_schedules":metrics,"candidate_cartesian_count":len(combos),"teachers_not_generated":True,
          "no_validation_or_held_features_or_labels_generated":True}
    clock=all_elapsed(blocks,spec,seed) if warm_timing else None
    return (q,k),schedule,result,clock


def labeled_panel(codes,table):
    a,i,b,j,l=table.T
    q=codes.query[a,i]
    left=codes.key[b,j]
    right=codes.key[b,l]
    f,g=codes.factors
    diff=(((q@f)*((left-right)@g))).sum(axis=-1)
    design.require(np.all(diff!=0),"E422 exact teacher tie, seed cannot be substituted")
    sign=np.r_[np.ones(codes.spec.half,dtype=np.int64),-np.ones(codes.spec.half,dtype=np.int64)]
    direct=(q@(f@ g.T))*(left-right)
    swapped=(q@((sign[:,None]*f)@(sign[:,None]*g).T))*(left-right)
    design.require(np.array_equal(direct.sum(axis=-1),diff)
                   and np.array_equal(swapped.sum(axis=-1),np.where(a==b,diff,-diff)),
                   "E422 raw exact teacher or alternative gauge sign law failed")
    return design.Panel(q,left,right,a*codes.spec.vertices+i,table,diff)
