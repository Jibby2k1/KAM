"""Generated metric, paired bootstrap, exact tie and no-row-output checks."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose, log, sqrt
from pathlib import Path

import numpy as np

import metrics_e380 as m


def close(a,b, *, abs_tol=2e-15):
    assert isclose(float(a),float(b),abs_tol=abs_tol,rel_tol=1e-14),(a,b)


def scores_from_correct(correctness, labels):
    correct = np.asarray(correctness,dtype=bool)
    yes = correct == np.asarray(labels,dtype=bool)[None,None,:]
    return np.stack((yes,~yes),axis=-1).astype(np.float64)


def independent_metrics(probabilities, truth):
    pred = [p > Fraction(1,2) for p in probabilities]
    tp = sum(t and p for t,p in zip(truth,pred,strict=True))
    tn = sum(not t and not p for t,p in zip(truth,pred,strict=True))
    fp = sum(not t and p for t,p in zip(truth,pred,strict=True))
    fn = sum(t and not p for t,p in zip(truth,pred,strict=True))
    pairs=list(product([p for p,y in zip(probabilities,truth,strict=True) if y],
                       [p for p,y in zip(probabilities,truth,strict=True) if not y]))
    favorable=sum((Fraction(1) if a>b else Fraction(1,2) if a==b else Fraction(0)) for a,b in pairs)
    n=len(truth)
    return {
        "tp":tp,"tn":tn,"fp":fp,"fn":fn,
        "correct":tp+tn,"accuracy":Fraction(tp+tn,n),
        "balanced_accuracy":(Fraction(tp,tp+fn)+Fraction(tn,tn+fp))/2,
        "yes_f1":Fraction(2*tp,2*tp+fp+fn),"no_f1":Fraction(2*tn,2*tn+fp+fn),
        "mcc":(tp*tn-fp*fn)/sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)),
        "auroc":favorable/len(pairs),
        "binary_nll_nats":fsum(-log(p if t else 1-p) for p,t in zip(probabilities,truth,strict=True))/n,
        "brier":sum((p-int(t))**2 for p,t in zip(probabilities,truth,strict=True))/n,
        "mean_signed_margin":fsum((1 if t else -1)*log(p/(1-p)) for p,t in zip(probabilities,truth,strict=True))/n,
        "exact_ties":sum(p==Fraction(1,2) for p in probabilities),
    }


def metric_oracle():
    truth=[True,True,False,False,True,False,True,False]
    prob=list(map(lambda x:Fraction(*x),((9,10),(1,2),(1,2),(4,5),(1,4),(1,4),(9,10),(1,10))))
    z=np.array([[log(p/(1-p)),0.] for p in prob],dtype=np.float64)
    z[1,0]=-0.0
    z[2,1]=-0.0
    z=np.broadcast_to(z,(7,3,8,2)).copy()
    frozen=z.copy()
    observed=m.grade(z,truth,[4,1,4,4,1,6,6,2])
    expect=independent_metrics(prob,truth)
    assert observed["model_order"][0]=="0-untouched-pretrained"
    assert observed["author_yes_rows"]==observed["author_no_rows"]==4
    for model in observed["models"].values():
        for results in model["modes"].values():
            assert results["confusion"]=={k:expect[k] for k in ("tp","tn","fp","fn")}
            for name,value in expect.items():
                if name not in ("tp","tn","fp","fn"):
                    close(results[name],value)
            assert results["exact_ties"]==2
            assert results["predicted_no"]==(results["confusion"]["fn"]+results["confusion"]["tn"])
    assert np.array_equal(z.view(np.uint64),frozen.view(np.uint64))
    assert all(not a["passes"] for a in observed["decisions"].values())
    all_tied=m.grade(np.zeros((7,3,4,2),dtype=np.float64),[False,True,True,False],[5,3,4,3])
    row=all_tied["models"][m.MODELS[0]]["modes"][m.MODES[0]]
    assert row["exact_ties"]==4 and row["predicted_yes"]==0 and row["correct"]==2
    assert row["auroc"]==.5 and row["balanced_accuracy"]==.5 and row["mcc"]==0.
    close(row["binary_nll_nats"],log(2))
    close(row["brier"],Fraction(1,4))
    one=m.grade(np.zeros((7,3,4,2),dtype=np.float64),[False]*4,[2,3,4,5])
    row=one["models"][m.MODELS[0]]["modes"][m.MODES[0]]
    assert row["accuracy"]==1. and row["yes_f1"]==0. and row["no_f1"]==1.
    assert row["auroc"] is None and row["balanced_accuracy"] is None and row["mcc"]==0.
    # Saturated probabilities still permit rank-based AUC. Common offsets
    # here are exactly representable, so unrounded logit differences agree.
    base=np.array([[1000.,0.],[1100.,0.],[-1100.,0.],[-1000.,0.]])
    truth=[False,True,False,True]
    big=np.broadcast_to(base,(7,3,4,2)).copy()
    large=m.grade(big,truth,[2,3,5,7])
    shifted=m.grade(big+2048.,truth,[2,3,5,7])
    assert large==shifted
    row=large["models"][m.MODELS[0]]["modes"][m.MODES[0]]
    assert row["auroc"]==.75 and row["binary_nll_nats"]==500.
    return True


def oracle_paired_counts(correct, weights):
    eps=[]
    for seed in range(3):
        kan,dot=2*seed+1,2*seed+2
        a=[sum(int(correct[kan,j,i])-int(correct[dot,j,i]) for i in weights) for j in range(3)]
        eps.append([*a,a[0]-a[1],a[0]-a[2]])
    return np.array(eps,dtype=np.int64).T


def bootstrap_oracle():
    labels=[False,True,True,False,False,True,False,True,True,False,True]
    group_ids=[917673400319,917673400327,917673400307,917673400327,917673400309,
               917673400319,917673400327,917673400307,917673400327,917673400327,917673400307]
    n=len(labels)
    r = np.random.Generator(np.random.PCG64(380203))
    correctness=r.integers(0,2,(7,3,n),dtype=np.int64).astype(bool)
    receipt=m.grade(scores_from_correct(correctness,labels),labels,group_ids)
    order=tuple(sorted(set(group_ids)))
    groups=[[i for i,k in enumerate(group_ids) if k==g] for g in order]
    dr=np.random.Generator(np.random.PCG64(m.BOOTSTRAP_SEED)).integers(0,len(groups),(m.DRAWS,len(groups)))
    correct_points=oracle_paired_counts(correctness,list(range(n)))
    rows=[]
    all_seed=[]
    wrong_denom=[]
    row_counts=[]
    for d in dr:
        wi=[i for index in d for i in groups[int(index)]]
        numerator=oracle_paired_counts(correctness,wi)
        row_counts.append(len(wi))
        all_seed.append(numerator/len(wi))
        rows.append(numerator.sum(axis=-1)/(3*len(wi)))
        wrong_denom.append(numerator.sum(axis=-1)/(3*n))
    expected_interval=np.percentile(rows,[2.5,97.5],axis=0)
    fixed=np.percentile(wrong_denom,[2.5,97.5],axis=0)
    assert np.max(np.abs(expected_interval-fixed))>.04
    expected_seeds=np.percentile(all_seed,[2.5,97.5],axis=0)
    for j,contrast in enumerate(m.CONTRASTS):
        observed=receipt["accuracy_contrasts"][contrast]
        assert observed["correctness_numerator_sum_across_seed_pairs"]==int(correct_points[j].sum())
        assert observed["equal_seed_pair_denominator"]==3*n
        close(observed["effect"],Fraction(int(correct_points[j].sum()),3*n))
        for end in (0,1):
            close(observed["paired_component_interval_95"][end],expected_interval[end,j])
        for s,seed in enumerate(m.SEEDS):
            row=observed["per_seed"][str(seed)]
            assert row["correctness_numerator"]==int(correct_points[j,s])
            close(row["effect"],Fraction(int(correct_points[j,s]),n))
            for end in (0,1):
                close(row["paired_component_interval_95"][end],expected_seeds[end,j,s])
    counts=receipt["bootstrap"]["resampled_row_count"]
    assert (counts["min"],counts["median"],counts["max"])==(min(row_counts),np.median(row_counts),max(row_counts))
    output=json.dumps(receipt,allow_nan=False)
    assert all(str(g) not in output for g in group_ids)
    assert not any(k in output for k in ('"ordinals"','"probability_per_row"','"raw_logits"','"group_ids"','"labels"'))
    return True


def decisions():
    n=50
    labs=[True,False]*(n//2)
    c=np.zeros((7,3,n),dtype=bool)
    for slot in m.KAM_SLOTS:
        c[slot,0,0]=True
    perfect=m.grade(scores_from_correct(c,labs),labs,[9]*n)
    for name in ("full_accuracy_gain","passage_specific_accuracy_advantage"):
        assert all(perfect["decisions"][name].values())
    assert perfect["accuracy_contrasts"]["kam_minus_dot_full"]["effect"]==.02
    c[m.KAM_SLOTS[0],0,1:5]=True
    c[m.KAM_SLOTS[1],0,1:5]=True
    c[m.KAM_SLOTS[2],0,0]=False
    mismatched=m.grade(scores_from_correct(c,labs),labs,[9]*n)
    for status in mismatched["decisions"].values():
        assert status["at_least_two_points"] and status["paired_95_lower_strictly_positive"]
        assert not status["all_paired_seeds_strictly_positive"] and not status["passes"]
    c=np.zeros((7,3,n),dtype=bool)
    for slot in m.KAM_SLOTS:
        c[slot,0,:2]=True
    uncertainty=m.grade(scores_from_correct(c,labs),labs,list(range(n)))
    for status in uncertainty["decisions"].values():
        assert status["at_least_two_points"] and status["all_paired_seeds_strictly_positive"]
        assert not status["paired_95_lower_strictly_positive"] and not status["passes"]
    c=np.zeros((7,3,n),dtype=bool)
    for slot in m.KAM_SLOTS:
        c[slot,0,:3]=True
        c[slot,1,:3]=True
        c[slot,2,:1]=True
    separated=m.grade(scores_from_correct(c,labs),labs,[8]*n)
    assert separated["decisions"]["full_accuracy_gain"]["passes"]
    assert not separated["decisions"]["passage_specific_accuracy_advantage"]["passes"]
    assert separated["accuracy_contrasts"]["full_minus_question_only_interaction"]["effect"]==.04
    return True


def rejected(fn, message):
    try:
        fn()
    except ValueError as error:
        assert str(error)==message,(str(error),message)
    else:
        raise AssertionError(f"Unexpected malformed input accepted for {message}")


def malformed_and_scale():
    values=np.zeros((7,3,2,2))
    labels=[True,False]
    groups=[1,4]
    for invalid,msg in (
        (lambda:m.grade(values[:6],labels,groups),"E380_ordered_floating_scores_shape"),
        (lambda:m.grade(values.astype(int),labels,groups),"E380_ordered_floating_scores_shape"),
        (lambda:m.grade(values,[0,1],groups),"E380_author_labels_must_be_aligned_booleans"),
        (lambda:m.grade(values,labels[:-1],groups),"E380_author_labels_must_be_aligned_booleans"),
        (lambda:m.grade(values,labels,[True,4]),"E380_aligned_component_ids_must_be_nonnegative_integers"),
        (lambda:m.grade(values,labels,[-1,4]),"E380_aligned_component_ids_must_be_nonnegative_integers"),
        (lambda:m.grade(values+np.inf,labels,groups),"E380_nonfinite_scores"),
    ):
        rejected(invalid,msg)
    bad=values.copy()
    bad[...,0]=1.1e308
    bad[...,1]=-1.1e308
    rejected(lambda:m.grade(bad,labels,groups),"E380_nonfinite_yes_minus_no_logit_margin")
    n=m.NOMINAL_ROWS
    labels=list(map(bool,np.arange(n)%2))
    z=np.zeros((7,3,n,2),dtype=np.float32)
    generated=m.grade(z,labels,list(range(n)))
    assert generated["rows"]==n and generated["bootstrap"]["components"]==n
    assert set(generated["bootstrap"]["resampled_row_count"].values())=={n}
    assert len(generated["models"])==7 and set(generated["accuracy_contrasts"])==set(m.CONTRASTS)
    return True


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    answers= {"tied_auc_confusions_nll_brier_and_margin_independent_oracle":metric_oracle(),
              "actual_unequal_component_denominator_all_8192_draw_oracle":bootstrap_oracle(),
              "exact_practical_and_sign_and_ci_boundaries":decisions(),
              "malformed_non_native_and_full_nominal_generated_geometry":malformed_and_scale()}
    assert all(answers.values())
    report={"study":"kam-e380-official-boolq-dev-v1","scope":"generated metrics fixture only",
            "native_rows_scores_labels_or_group_maps_opened":False,
            "checked":answers,"registered_resamples":m.DRAWS,"registered_rng_seed":m.BOOTSTRAP_SEED,
            "generated_nominal_rows":m.NOMINAL_ROWS}
    payload=(json.dumps(report,allow_nan=False,sort_keys=True,indent=2)+"\n").encode("ascii")
    with args.output.open("xb") as output:
        output.write(payload)
    print(sha256(payload).hexdigest())


if __name__=="__main__":
    main()
