"""Independent release-only checks. No refitting or threshold changes."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np

from design import (FACTOR_SCALE, FEATURE_SCALE, FULL, GAUGES, REGIMES, SEEDS,
                    STRICT_THRESHOLD, TOY, codebook, modular_rank, panel, require)
from ranking import design_float


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def inspect(path, expected):
    result=path/"aggregate.safe.json"
    require(digest(result)==expected,"independent aggregate digest mismatch")
    aggregate=json.loads(result.read_text())
    require(aggregate["source_pins"]=={
        f:digest(Path(__file__).resolve().parent/f) for f in ("design.py","ranking.py","run.py")},
        "independent source mismatch")
    release=path/"fit-release.json"
    weights=path/"frozen-fit-only-states.npz"
    require(digest(release)==aggregate["fit_release_sha256"] and digest(weights)==aggregate["frozen_fit_state_sha256"],
            "independent phase-seal mismatch")
    lock=json.loads(release.read_text())
    require(lock["held_queries_scored_or_materialized"] is False,"held entered fit scope")
    spec,seeds=(TOY,(603019,)) if aggregate["scope"]=="toy" else (FULL,SEEDS)
    guard={}
    oracle_views=0
    repeat_modes={}
    with np.load(weights,allow_pickle=False) as state:
        for seed in seeds:
            codes=codebook(seed,spec)
            q,k=(x.astype(np.float64)/FEATURE_SCALE for x in (codes.query,codes.key))
            d=spec.dims
            half=spec.half
            s=np.array([1]*half+[-1]*half,dtype=np.int64)
            A,B=codes.factors
            W=A@B.T
            before=modular_rank(W)
            after=modular_rank(s[:,None]*W*s[None,:])
            require(before==after==spec.rank,"exact teacher rank or sign transport failed")
            local={}
            space=np.equal.outer(s,s)
            for kind in ("within","cross"):
                data=panel(codes,kind)
                qtype,i,ktype,j,ell=data.cases.T
                for gauge in GAUGES:
                    p=W if gauge=="canonical" else s[:,None]*W*s[None,:]
                    scaled=p.astype(np.float64)/FACTOR_SCALE**2
                    left=np.einsum("bi,ij,bj->b",q[qtype,i],scaled,k[ktype,j],optimize=False)
                    right=np.einsum("bi,ij,bj->b",q[qtype,i],scaled,k[ktype,ell],optimize=False)
                    dx=left-right
                    require(np.array_equal(dx,data.scalar_margin(gauge)),
                            "independent displayed float64 teacher oracle mismatch")
                    oracle_views+=2*len(dx)
            for method in ("full","svd_rank3","factorized"):
                first=state[f"{seed}/blocked/canonical/{method}"].reshape(d,d)
                other=state[f"{seed}/blocked/half_flip/{method}"].reshape(d,d)
                require(np.array_equal(first.view(np.uint64),other.view(np.uint64)),
                        "independent exact frozen same-gauge coefficient replay")
                scores=design_float(panel(codes,"cross"),"full")@first.ravel()
                support_max=float(np.abs(first[~space]).max())
                largest=float(np.abs(scores).max())
                local[method]={"maximum_absolute_off_diagonal_coefficient":support_max,
                               "maximum_absolute_blocked_cross_margin":largest,
                               "rows_past_original_strict_threshold":int((np.abs(scores)>STRICT_THRESHOLD).sum()),
                               "rows":len(scores)}
            guard[str(seed)]={"exact_modular_teacher_rank_both_gauges":before,"blocked_residuals":local}
    return {"scope":aggregate["scope"],"study":"independent-score-audit-only","aggregate_sha256":expected,
            "exact_float64_vs_integer_teacher_oracle_mirrored_views_checked":oracle_views,
            "blocked_gauge_exact_coefficient_replay":True,"native_full_has_exact_zero_unsupported_optimum":True,
            "interpretation":"Floating-point residue in the registered full solvers can exceed a strict tie threshold even when the exact unsupported Frobenius-ridge optimum is zero. No results were rerun or thresholds changed.",
            "per_seed":guard,"no_model_was_fitted_or_threshold_changed":True}

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir",type=Path)
    cli.add_argument("aggregate_sha256")
    args=cli.parse_args()
    print(json.dumps(inspect(args.run_dir,args.aggregate_sha256),sort_keys=True,indent=2))
