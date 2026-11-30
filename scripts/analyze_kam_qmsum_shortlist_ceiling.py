#!/usr/bin/env python3
"""Decompose observed QMSum span coverage into shortlist and set-selection limits."""

import argparse
from fractions import Fraction
from itertools import combinations
from math import ceil
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from audit_kam_natural_data import digest
from eval_kam_longbench_multifield import document_ci
from kam_math_kl_protocol import write_json
from kam_qmsum_span_balance import INCLUDE, SPLITS, load_index, locked
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-qmsum-annotated-shortlist-ceiling-v1"
SOURCES = ("frozen-e5","lexical","rrf","pooled","balanced")
DEPTHS = (8,12,16,24,32,48)


def shares(counts, totals, chosen):
    token_counts = counts[:,chosen].sum(axis=1)
    return [Fraction(int(got),int(total)) for got,total in zip(token_counts,totals,strict=True)]


def best_subset(counts, totals, indices, budget):
    """Verify a feasible witness and infeasibility at the next possible fraction."""
    n = len(indices)
    assert n >= budget or budget == 0
    if n == budget:
        chosen = list(indices)
        covered = shares(counts,totals,chosen)
        return min(covered), chosen, covered, "entire-pool", None
    pool = counts[:,indices]
    # Use equal total scaling for the continuous temporary variable and for each
    # span constraint. The next solve below uses exact integer token thresholds.
    scaled = pool/totals[:,None]
    constraint = np.vstack((np.r_[np.ones(n),0],np.c_[scaled,-np.ones(len(totals))]))
    problem = LinearConstraint(constraint,np.r_[budget,np.zeros(len(totals))],
                               np.r_[budget,np.full(len(totals),np.inf)])
    solved = milp(np.r_[np.zeros(n),-1.],integrality=np.r_[np.ones(n),0],
                  bounds=Bounds(np.zeros(n+1),np.ones(n+1)),
                  constraints=problem,options={"mip_rel_gap":0.0,"time_limit":20.0})
    assert solved.success and solved.x is not None,(solved.status,solved.message)
    chosen = [indices[i] for i in np.flatnonzero(solved.x[:n]>.5)]
    assert len(chosen)==budget
    covered = shares(counts,totals,chosen)
    value = min(covered)
    assert abs(float(value)+solved.fun)<1e-6
    if value == 1:
        return value,chosen,covered,"unit-upper-bound",None
    # Every possible strict improvement has at least the next integer number
    # of tokens for EACH span, so exclusion here is an exact discreteness test.
    cutoff = [value.numerator*int(total)//value.denominator+1 for total in totals]
    matrix = np.vstack((np.ones(n),pool))
    verify = milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),
                  constraints=LinearConstraint(matrix,np.r_[budget,cutoff],np.r_[budget,np.full(len(totals),np.inf)]),
                  options={"mip_rel_gap":0.0,"time_limit":20.0})
    assert verify.status == 2,(verify.status,verify.message,cutoff)
    return value,chosen,covered,"next-token-threshold-infeasible",cutoff


def fixture():
    rng = np.random.default_rng(92106)
    largest_error = Fraction(0)
    for trial in range(30):
        spans = 2+trial%3
        counts = rng.integers(0,10,(spans,7))
        totals = counts.sum(axis=1)+rng.integers(0,4,spans)
        for budget in (2,3,5):
            upper, *unused = best_subset(counts,totals,list(range(7)),budget)
            brute = max(min(shares(counts,totals,list(ids))) for ids in combinations(range(7),budget))
            largest_error = max(largest_error,abs(upper-brute))
    assert largest_error == 0
    return {"exhaustive_cross_checks":90,"maximum_fraction_error":float(largest_error)}


def solve(work, output):
    cases,features,parents = locked(work)
    select = work/"span-selection.json"
    outcome = work/"span-test-outcomes.json"
    prior = read(work/"span-test-summary.json")
    fitted = read(select)
    assert prior["raw_sha256"][select.stem]==digest(select)
    assert prior["raw_sha256"][outcome.stem]==digest(outcome)
    published = read(outcome)["sources"]
    assert fitted["parents"]==parents
    results = []
    audit = fixture()
    for split in SPLITS[2:]:
        material = work/f"span-material-{split}.json"
        assert digest(material)==cases["partitions"][split]["sha256"]
        native = read(material)["queries"]
        matrix,index = load_index(work,split,cases,features)
        checked = published[split]["records"]
        assert [r["id"] for r in index]==[r["id"] for r in native]==[r["id"] for r in checked]
        normalized = (matrix-np.asarray(fitted["center"]))/np.asarray(fitted["scale"])
        weights = {arm:np.asarray(result["chosen_weights"]) for arm,result in fitted["fitted"].items()}
        for inputs,meta,observed in zip(native,index,checked,strict=True):
            counts = np.asarray(inputs["witness_counts"])
            totals = np.asarray(inputs["witness_totals"])
            row_count = meta["width"]
            assert counts.shape==(inputs["spans"],row_count) and np.all(counts.sum(axis=1)<=totals)
            block = slice(meta["start"],meta["start"]+row_count)
            ranks = {"frozen-e5":np.argsort(-matrix[block,0],kind="stable"),
                     "lexical":np.argsort(-matrix[block,4],kind="stable"),
                     **{arm:np.argsort(-(normalized[block]@w),kind="stable") for arm,w in weights.items()}}
            for mode,order in ranks.items():
                saved = observed["selection"][mode]
                assert sorted(order[:INCLUDE])==saved,(inputs["id"],mode)
                assert np.allclose([float(x) for x in shares(counts,totals,saved)],observed["span_coverage"][mode])
            reciprocal = np.zeros(row_count)
            for order in (ranks["frozen-e5"],ranks["lexical"]):
                reciprocal[order] += 1/(60+np.arange(1,row_count+1))
            ranks["rrf"] = np.argsort(-reciprocal,kind="stable")
            solved = {}
            cells = {}
            subsets = {tuple(range(row_count))}
            for order in ranks.values():
                subsets.update(tuple(sorted(order[:k].tolist())) for k in DEPTHS)
            for candidate in sorted(subsets,key=lambda seq:(len(seq),seq)):
                floor, chosen, covered, certificate, threshold = best_subset(counts,totals,list(candidate),INCLUDE)
                union = min(shares(counts,totals,list(candidate)))
                assert union >= floor
                solved[candidate] = {"minimum_span":float(floor),"exact_minimum":str(floor),
                    "pool_union_minimum":float(union),"selected":chosen,"span_coverage":[float(x) for x in covered],
                    "certificate":certificate,"excluded_next_token_thresholds":threshold}
            all_chunks = solved[tuple(range(row_count))]
            for mode in SOURCES:
                cells[mode] = {}
                previous = -1
                for k in DEPTHS:
                    subset = tuple(sorted(ranks[mode][:k].tolist()))
                    hit = solved[subset]
                    floor = hit["minimum_span"]
                    assert previous<=floor<=all_chunks["minimum_span"]+1e-12
                    cells[mode][str(k)] = {"pool_size":len(subset),"pool":list(subset),**hit}
                    previous = floor
            results.append({"id":inputs["id"],"doc":inputs["doc"],"split":split,"n_chunks":row_count,
                "witness_counts":counts.tolist(),"witness_totals":totals.tolist(),
                "mean_oracle_minimum":min(observed["span_coverage"]["oracle"]),
                "full_pool":all_chunks,"shortlists":cells})
    assert len(results)==49 and len({r["doc"] for r in results})==23
    path = output.parent/"qmsum-shortlist-outcomes.json"
    write_json(path,{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"fixture":audit,
          "original_summary_sha256":digest(work/"span-test-summary.json"),"original_outcomes_sha256":digest(outcome),
          "feature_parents":parents,"rows":results})
    documents = np.asarray([r["doc"] for r in results])
    full = np.asarray([r["full_pool"]["minimum_span"] for r in results])
    observed = np.asarray([r["shortlists"]["frozen-e5"]["8"]["minimum_span"] for r in results])
    metrics = {}
    for mode in SOURCES:
        metrics[mode] = {}
        for k in DEPTHS:
            cell = [r["shortlists"][mode][str(k)] for r in results]
            ceiling = np.asarray([row["minimum_span"] for row in cell])
            union = np.asarray([row["pool_union_minimum"] for row in cell])
            budget_fraction = float((ceiling.mean()-observed.mean())/(full.mean()-observed.mean()))
            metrics[mode][str(k)] = {
                "ceiling":document_ci(ceiling[None,:],documents),
                "gain_vs_observed_e5":document_ci((ceiling-observed)[None,:],documents),
                "gap_to_full_pool":document_ci((full-ceiling)[None,:],documents),
                "headroom_fraction_over_observed_e5":budget_fraction,
                "union_minimum":float(union.mean()),
                "fraction_any_span_in_pool_empty":float((union==0).mean()),
            }
    mean_oracle = np.asarray([r["mean_oracle_minimum"] for r in results])
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":{path.stem:digest(path)},"queries":len(results),
         "meetings":len(set(documents)),"fixture":audit,"observed_e5":float(observed.mean()),
         "max_min_oracle":document_ci(full[None,:],documents),
         "gain_over_mean_coverage_oracle":document_ci((full-mean_oracle)[None,:],documents),
         "shortlists":metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    solve(args.work,args.output)
