"""Independent E420 replay of graph counts, rank logic and registered contrast."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from run import BOOT_DRAWS, BOOT_SEED, config, design, digest, dose_design, save


HERE=Path(__file__).resolve().parent
PINS={"source":"a20f70da7e8e89a4ca8b4fd4e5efe1d9e9df6e20206d0e79581055ab1485d073",
      "aggregate":"934e103ff10b8038c644382eba9a55a0f4f32cdc4b527122b87b7b2a973a6055",
      "fit-release":"30bef9549f0a311f019927eef9cb11950ca8e81a90de555edc16af861ac41d62",
      "states":"eddb9869fa301c16cb9f161b094a37f15fdc85b1240d55b1aaf768be02f9c34a"}


def manual_source(spec,doses):
    roster=2*spec.vertices
    cases={}
    for dose in doses:
        ordered=[]
        src=Counter()
        dst=Counter()
        for q in range(roster):
            qt,qi=divmod(q,spec.vertices)
            for j in range(spec.diagonal_stop//2):
                diag=j<spec.diagonal_stop//2-dose
                kt=qt if diag else 1-qt
                t=2*j if diag else 2*(j-(spec.diagonal_stop//2-dose))
                left,right=((qi+t+i)%spec.vertices for i in (0,1))
                ordered.append((qt,qi,kt,left,right))
                src[q]+=2
                dst[kt*spec.vertices+left]+=1
                dst[kt*spec.vertices+right]+=1
        assert len(src)==len(dst)==roster and set(src.values())==set(dst.values())=={spec.diagonal_stop}
        r=np.array(ordered,dtype="<i8")
        cases[dose]=r
    return cases


def independently_counted_successes(panel,coef,gauge):
    scaled=(panel.query/8.,panel.left/8.,panel.right/8.)
    d=scaled[0].shape[-1]
    w=coef.reshape(d,d)
    a=np.einsum("ni,ij,nj->n",scaled[0],w,scaled[1],optimize=False)
    b=np.einsum("ni,ij,nj->n",scaled[0],w,scaled[2],optimize=False)
    y=np.sign(panel.targets(gauge))
    good=(a-b)*y>design.STRICT_THRESHOLD
    return good.reshape(len(np.unique(panel.group)), -1)


def exact_paired(factors,seeds,queries,denominator):
    gen=np.random.Generator(np.random.PCG64(BOOT_SEED))
    seed=gen.integers(0,seeds,(BOOT_DRAWS,seeds))
    group=gen.integers(0,queries,(BOOT_DRAWS,seeds,queries),dtype=np.int32)
    per_draw=np.array([sum(int(factors[s][g].sum()) for s,g in zip(ss,gg,strict=True))
                       for ss,gg in zip(seed,group,strict=True)])
    return (100*np.quantile(per_draw,[.025,.975])/(seeds*queries*denominator)).tolist()


def audit(where):
    files={"source":HERE/"FULL_SOURCE.safe.json","aggregate":where/"aggregate.safe.json",
           "fit-release":where/"fit-release.json","states":where/"fit-only-states.npz"}
    assert {k:digest(p) for k,p in files.items()}==PINS
    data=json.loads(files["aggregate"].read_text())
    source=json.loads(files["source"].read_text())
    fit=json.loads(files["fit-release"].read_text())
    assert fit["all_fit_cells"]==50 and fit["any_assessment_values_or_labels_materialized"] is False
    spec,seeds,doses=config(False)
    layout=manual_source(spec,doses)
    assert all(source["shape"]["fit"][str(d)]["ordered_case_sha256"]==design.pin(r)
               for d,r in layout.items())
    methods=("factorized","full")
    grids={name:{group:{} for group in ("pair","complete_query")} for name in methods}
    slopes=[]
    with np.load(files["states"],allow_pickle=False) as states:
        for seed in seeds:
            codes=design.codebook(seed,spec)
            held=design.panel(codes,"cross")
            for d in doses:
                p=dose_design.exact_panel(codes,layout[d])
                expected=72 if d==0 else 144
                assert design.modular_rank(p.feature_matrix())==expected
                for name in methods:
                    both=[]
                    for gauge in design.GAUGES:
                        w=states[f"{seed}/{d}/{gauge}/{name}"]
                        good=independently_counted_successes(held,w,gauge)
                        recorded=data["per_seed_metrics"][str(seed)][str(d)][gauge]["cross"][name]
                        assert good.mean()==recorded["strict_both_orders_accuracy"] and good.all(
                            axis=1).mean()==recorded["strict_all_candidate_pairs_per_query"]
                        both.append(good)
                    grids[name]["pair"].setdefault(d,[]).append(sum(x.sum(axis=1) for x in both))
                    grids[name]["complete_query"].setdefault(d,[]).append(sum(x.all(axis=1).astype(int) for x in both))
    for name in methods:
        for measure,den in (("pair",12),("complete_query",2)):
            p0=np.asarray(grids[name][measure][1])
            p1=np.asarray(grids[name][measure][6])
            differences=p1-p0
            ci=exact_paired(differences,len(seeds),2*spec.vertices,den)
            expected=data["curves"]["cross"][name]["final_vs_first_full_rank"][measure]
            point=float(differences.mean())*100/den
            assert np.allclose(ci,expected["conditional_crossed_bootstrap_95_pp"],atol=1e-12,rtol=0)
            assert abs(point-expected["point_pp"])<1e-12
            slopes.append({"model":name,"metric":measure,"exact_integer_difference_total":int(differences.sum()),
                           "point_pp":point,"95_pp":ci})
    return {"study":"E420-independent-audit-v1","prior_pins":PINS,"no_refits":True,
        "independent_full_matrix_modular_ranks":True,"independent_direct_binary64_scores_match_frozen_outcome":True,
        "exact_query_key_marginal_checks":True,"independent_integer_bootstrap":slopes}


if __name__=="__main__":
    save(Path(sys.argv[2]),audit(Path(sys.argv[1])))
