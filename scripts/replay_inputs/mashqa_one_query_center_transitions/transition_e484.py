"""Changed and retained evidence ranking under a fixed score correction."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np


METHODS = ("global", "conditional", "donor")


def fields(first, second, left, right):
    a = [Fraction(float(x)) for x in first]
    b = [Fraction(float(x)) for x in second]
    direction = [x-y for x,y in zip(a,b,strict=True)]
    average = [(x+y)/2 for x,y in zip(a,b,strict=True)]
    pairs = tuple(product(left, right))
    raw = min(min(a[i]-a[j], b[j]-b[i]) for i,j in pairs)
    ideal = min((direction[i]-direction[j])/2 for i,j in pairs)
    excess = max(abs(average[i]-average[j]) for i,j in pairs)
    checked = min((direction[i]-direction[j])/2-abs(average[i]-average[j]) for i,j in pairs)
    if checked != raw:
        raise ValueError("e484-exact-pair-margin-identity")
    return {"raw":raw, "ideal":ideal, "contrast":excess, "d":tuple(direction)}


def summary(score_panel, rank_panel, pairs, seeds, rows):
    counts = {m:Counter() for m in METHODS}
    changed_by_comp = {m:np.zeros((len(seeds),len(pairs.pairs)),np.float64) for m in METHODS}
    contrast = {m:[] for m in ("true", *METHODS)}
    for i,(left,right) in enumerate(pairs.pairs):
        o = pairs.offsets
        left_sl = slice(o[left], o[left+1])
        right_sl = slice(o[right], o[right+1])
        first, second = pairs.support[left], pairs.support[right]
        a, b = sorted(first-second), sorted(second-first)
        shared = first & second
        for seed_i,seed in enumerate(seeds):
            index = rows["true",seed]
            stock = fields(score_panel[index,left_sl],score_panel[index,right_sl],a,b)
            contrast["true"].append(float(stock["contrast"]))
            stock_exact = stock["raw"] > 0
            stock_eligible = stock["ideal"] > 0

            def has_all(index, span):
                return shared <= set(rank_panel[index,span][:5].tolist())

            old_common = bool(shared) and has_all(index,left_sl) and has_all(index,right_sl)
            for method in METHODS:
                new_ix = rows[method,seed]
                current = fields(score_panel[new_ix,left_sl],score_panel[new_ix,right_sl],a,b)
                contrast[method].append(float(current["contrast"]))
                new_exact = current["raw"] > 0
                control_same = stock["d"] == current["d"]
                dest = counts[method]
                dest["original_strict_success"] += int(stock_exact)
                dest["original_failure_positive_direction"] += int(not stock_exact and stock_eligible)
                dest["original_failure_zero_direction"] += int(not stock_exact and stock["ideal"] == 0)
                dest["original_failure_wrong_direction"] += int(not stock_exact and stock["ideal"] < 0)
                dest["repairable_failure_restored"] += int(not stock_exact and stock_eligible and new_exact)
                dest["strict_success_destroyed"] += int(stock_exact and not new_exact)
                dest["strict_post_correction_success"] += int(new_exact)
                dest["finite_difference_changed"] += int(not control_same)
                dest["strict_success_despite_original_nonpositive_direction"] += int(not stock_eligible and new_exact)
                dest["stock_common_complete_at5"] += int(old_common)
                corrected_common = has_all(new_ix,left_sl) and has_all(new_ix,right_sl)
                dest["stock_common_complete_at5_lost"] += int(old_common and not corrected_common)
                dest["strict_restored_while_common_complete_at5_lost"] += int(
                    old_common and not corrected_common and not stock_exact and stock_eligible and new_exact)
                changed_by_comp[method][seed_i,i] = int(new_exact)-int(stock_exact)
    n = len(pairs.pairs)
    nseed = len(seeds)
    ncr = 20_000
    rng=np.random.Generator(np.random.PCG64(484091))
    doc = rng.multinomial(n,np.full(n,1/n),size=ncr)/n
    reps = rng.multinomial(nseed,np.full(nseed,1/nseed),size=ncr)/nseed
    net={}
    for m, table in changed_by_comp.items():
        c=counts[m]
        assert sum(c[x] for x in ("original_strict_success","original_failure_positive_direction",
                                 "original_failure_zero_direction","original_failure_wrong_direction"))==n*nseed
        assert c["strict_post_correction_success"] == (c["original_strict_success"] +
            c["repairable_failure_restored"] + c["strict_success_despite_original_nonpositive_direction"] -
            c["strict_success_destroyed"])
        net[m]={"mean":float(table.mean()),"paired_95":np.quantile(((doc@table.T)*reps).sum(axis=1),[.025,.975]).tolist()}
    return {"trials":n*nseed,"pairs":n,"seed_count":nseed,"paired_net_strict":net,
            "transition_counts":{m:dict(c) for m,c in counts.items()},
            "maximum_within_twin_absolute_midpoint_error_contrast_median":{m:float(np.median(x)) for m,x in contrast.items()}}
