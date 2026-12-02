"""Independently rebuild the E272 aggregate means and held release decision."""
import json
from hashlib import sha256
from pathlib import Path
from math import isclose
from statistics import mean
from itertools import product


HERE=Path(__file__).resolve().parent
SEALS={"development-seal.json":"299563761fb8541324dc8fcb380022667075f343551638442e4f838ce766d8a0",
       "generated-admission.json":"0847fac540c9de9b3eee02d848eca1b84bb118f60f4bf6ce9396d227f0054bab"}
ARMS=("K1","T1")
ORDERS=("shuffle","certificate_first")
EARLY=("384","1536","6144","12288")
LATE=("12288","24576")


def load(name):
    raw=(HERE/name).read_bytes()
    assert sha256(raw).hexdigest()==SEALS[name]
    return json.loads(raw)


def main():
    source=load("development-seal.json")
    canary=load("generated-admission.json")
    assert canary["fit_projection_passed"] and canary["execution"]=="deterministic-eager-v2"
    assert all(x["exact_tensor_hash_vs_eager"] and x["exact_optimizer_hash_vs_eager"] for x in canary["arms"].values())
    assert source["complete_cells"]==24 and source["final_targets_constructed"] is False
    assert source["timing_sha256"]==SEALS["generated-admission.json"]
    axes={tuple(k.split("-")):v for k,v in source["absolute_curves"].items()}
    strata={roster:sorted({seed for i,seed,mode,arm in axes if i==roster}) for roster in ("0","1")}
    assert all(len(s)==3 for s in strata.values())
    assert set(axes)=={(i,s,m,a) for i,ss in strata.items() for s in ss for m,a in product(ORDERS,ARMS)}
    eligible=[]
    for i,ss in strata.items():
        for s in ss:
            if all(axes[i,s,m,a][age]["fit"]["strict_group_accuracy"]>=.99 and
                   axes[i,s,m,a][age]["development"]["strict_group_accuracy"]>=.90
                   for m,a,age in product(ORDERS,ARMS,LATE)):
                eligible.append(int(s))
    assert not eligible and source["eligible_seeds"]==eligible and not source["fourier_development_gate_passed"]
    checked=0
    for key,products in source["curriculum_minus_shuffle"].items():
        ages=EARLY if key=="early_mean" else (key,)
        for label,field,scale in (("strict_accuracy_points","strict_group_accuracy",100),
                                   ("equal_group_nll_nats","mean_group_nll",1)):
            effects={arm:{s:scale*mean(axes[i,s,"certificate_first",arm][age]["development"][field]
                                      -axes[i,s,"shuffle",arm][age]["development"][field] for age in ages)
                          for i,ss in strata.items() for s in ss} for arm in ARMS}
            effects["K1_minus_T1_effect"]={s:effects["K1"][s]-effects["T1"][s] for s in effects["K1"]}
            for arm,scores in effects.items():
                row=products[label][arm]
                assert all(isclose(v,row["seed_means"][s],abs_tol=1e-11) for s,v in scores.items())
                assert isclose(mean(scores.values()),row["fixed_two_roster_mean"],abs_tol=1e-11)
                assert row["positive_seed_count"]==sum(v>0 for v in row["seed_means"].values())
                checked+=len(scores)
    primary=source["curriculum_minus_shuffle"]["early_mean"]["strict_accuracy_points"]
    gates={arm:primary[arm]["fixed_two_roster_mean"]>=5 and
        primary[arm]["95pct_conditional_paired_seed_and_common_group_interval"][0]>0 and
        primary[arm]["positive_seed_count"]>=4 and
        all(any(primary[arm]["seed_means"][s]>0 for s in ss) for ss in strata.values()) for arm in ARMS}
    assert gates==source["development_acquisition_claim_passed"]
    print(json.dumps({"checked_mean_by_age_metric_seed":checked,"complete_fit_cells":source["complete_cells"],
                      "primary_acquisition_gates":gates,"released_held_role":False},indent=2,sort_keys=True))


if __name__=="__main__":
    main()
