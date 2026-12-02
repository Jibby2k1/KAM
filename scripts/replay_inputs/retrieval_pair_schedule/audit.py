"""Recheck E422's selected geometry and held contrast without refitting."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from run import DRAW_SEED,DRAWS,design,options,schedule,sha,write

PINS={"source":"1cd66bb45d9aed2cc1aeed154ee34d87958d840b09b93c9be1e1fdbbbaad300f",
      "selection_timing":"01d7202f49b8c45edd77c3f0b0582a6afd9c202b772dee775331efcb65a0e071",
      "aggregate":"a87d1acb738fefa7150d202b34a01fcce111ac331364af28ed6613e52dc1f6e0",
      "fit":"5c0b6d700295ff084112b4b95f63521fd6e89cae4fafecf60a49a22240e5d4d1",
      "weights":"4a611a60ddc1583115b419d760a8db7a4efdd960ec4b0c25c355f1fdaa02b49d"}


def conceptual_pair_scores(held,W,g):
    q,l,r=(x.astype(np.float64)/8 for x in (held.query,held.left,held.right))
    D=W.reshape(q.shape[-1],q.shape[-1])
    score=lambda a:np.einsum("bi,ij,bj->b",q,D,a,optimize=False)
    good=(score(l)-score(r))*np.sign(held.targets(g))>design.STRICT_THRESHOLD
    return good.reshape(len(np.unique(held.group)),-1)


def manual_pairs(spec,chosen):
    table=[]
    src=Counter()
    dst=Counter()
    N=spec.vertices
    for a,q in product(range(2),range(N)):
        for j in range(spec.diagonal_stop//2):
            b,t=(a,2*j) if j<spec.diagonal_stop//2-1 else (1-a,chosen[a])
            args=(a,q,b,(q+t)%N,(q+t+1)%N)
            table.append(args)
            src[a,q]+=2
            dst[b,args[-2]]+=1
            dst[b,args[-1]]+=1
    assert set(src.values())==set(dst.values())=={spec.diagonal_stop}
    return np.array(table,dtype="<i8")


def verify_block_scores(c,cert):
    vals={}
    traces={}
    for a in range(2):
        vals[a]={}
        traces[a]={}
        for t,row in cert["all_allowed_cross_blocks"][str(a)].items():
            h=int(t)
            B=np.stack([np.outer(c.query[a,q],c.key[1-a,(q+h)%c.spec.vertices]-
                                            c.key[1-a,(q+h+1)%c.spec.vertices]).ravel()
                        for q in range(c.spec.vertices)])
            W=B[:,(B!=0).any(axis=0)]
            assert W.shape[1]==c.spec.half**2
            s=np.linalg.svd(W/64.,compute_uv=False)
            eigen=s*s/len(W)
            v=float(np.log(eigen+.01).sum())
            trace=float(eigen.sum())
            assert abs(v-row["regularized_logdet"])<1e-12
            assert abs(eigen[-1]-row["minimum_gram_eigenvalue"])<1e-12
            assert abs(trace-row["Gram_trace"])<1e-12
            vals[a][h]=v
            traces[a][h]=trace
    choices=list(product(vals[0],vals[1]))
    best=min(choices,key=lambda x:(-(vals[0][x[0]]+vals[1][x[1]]),x))
    assert list(best)==cert["all_schedules"]["logdet"]["selected_start_offsets"]
    summary={arm:sum(traces[m][h] for m,h in enumerate(rec["selected_start_offsets"]))
             for arm,rec in cert["all_schedules"].items()}
    return summary


def paired_integer(arr,den):
    rng=np.random.Generator(np.random.PCG64(DRAW_SEED))
    seed=rng.integers(0,arr.shape[0],(DRAWS,arr.shape[0]))
    query=rng.integers(0,arr.shape[1],(DRAWS,*arr.shape),dtype=np.int32)
    sums=np.array([sum(int(arr[s][q].sum()) for s,q in zip(ss,qq,strict=True))
                   for ss,qq in zip(seed,query,strict=True)])
    return {"integer_difference":int(arr.sum()),"exact_trial_denominator":arr.size*den,
            "point_pp":100.*arr.sum()/(den*arr.size),
            "bootstrap_95_pp":(100.*np.quantile(sums,[.025,.975])/(den*arr.size)).tolist()}


def audit(root,report):
    p={"source":root/"FULL_SOURCE.safe.json","selection_timing":root/"FULL_SELECTION_TIMING.safe.json",
       "aggregate":report/"aggregate.safe.json","fit":report/"fit-release.json",
       "weights":report/"frozen-fit-weights.npz"}
    assert {n:sha(path) for n,path in p.items()}==PINS
    raw=json.loads(p["aggregate"].read_text())
    first=json.loads(p["source"].read_text())
    fit=json.loads(p["fit"].read_text())
    assert fit["total_cells"]==60 and fit["no_held_inputs_materialized_before_sealing"] is True
    spec,seeds=options(False)
    pair=[]
    complete=[]
    diagnostics=[]
    with np.load(p["weights"],allow_pickle=False) as w:
        for seed in seeds:
            c=design.codebook(seed,spec)
            deck=first["scope_certification"][str(seed)]
            traces=verify_block_scores(c,deck)
            diagnostics.append({"seed":seed,"logdet_sum_Gram_trace":traces["logdet"],
                   "uniform_mean_sum_Gram_trace":float(np.mean([traces[f"uniform{i}"] for i in range(4)]))})
            p0={}
            c0={}
            held=design.panel(c,"cross")
            for arm in schedule.SCHEDULES:
                table=manual_pairs(spec,deck["all_schedules"][arm]["selected_start_offsets"])
                assert design.pin(table)==deck["all_schedules"][arm]["layout_sha256"]
                A=schedule.labeled_panel(c,table).feature_matrix()
                assert design.modular_rank(A)==144
                rr=[conceptual_pair_scores(held,w[f"{seed}/{arm}/{g}"],g) for g in design.GAUGES]
                for g,good in zip(design.GAUGES,rr,strict=True):
                    target=raw["per_seed_paired_gauge_scorecards"][str(seed)][arm][g]["cross"]
                    assert good.mean()==target["strict_both_orders_accuracy"]
                    assert good.all(axis=1).mean()==target["strict_all_candidate_pairs_per_query"]
                p0[arm]=sum(x.sum(axis=1) for x in rr)
                c0[arm]=sum(x.all(axis=1).astype(np.int64) for x in rr)
            pair.append(4*p0["logdet"]-sum(p0[f"uniform{i}"] for i in range(4)))
            complete.append(4*c0["logdet"]-sum(c0[f"uniform{i}"] for i in range(4)))
    score={"pair":paired_integer(np.stack(pair),48),
           "complete_query":paired_integer(np.stack(complete),8)}
    for name,summary in score.items():
        target=raw["held"]["cross"]["paired_logdet_minus_uniform"][name]
        assert abs(summary["point_pp"]-target["point_pp"])<1e-12
        assert np.allclose(summary["bootstrap_95_pp"],target["conditional_paired_95_pp"],atol=1e-12,rtol=0)
    return {"study":"E422-independent-audit-v1","pins":PINS,"independent_SVD_logdet_and_exact_global_maximum_checks":True,
        "independent_fit_marginal_and_modular_rank_checks":True,"frozen_score_point_replay":score,
        "descriptive_feature_trace":diagnostics,"no_refits_no_additional_held_source":True}


if __name__=="__main__":
    write(Path(sys.argv[3]),audit(Path(sys.argv[1]),Path(sys.argv[2])))
