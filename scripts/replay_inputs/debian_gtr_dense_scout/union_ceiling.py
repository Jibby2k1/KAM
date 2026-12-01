#!/usr/bin/env python3
"""Recompute shortlist union ceiling from sealed local records, returning aggregates only."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
BODY = ROOT.parent / "debian_development_body_lexical_scout"
OUT = ROOT / "retrospective-union.json"
ARMS = ("lexical", "dense", "hybrid")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def gzip_read(path):
    with gzip.open(path, "rb") as stream:
        return json.load(stream)


def main(output):
    seal = read(ROOT / "rank-seal.json")
    ranked_path = ROOT / "restricted/ranks.json.gz"
    assert digest(ranked_path) == seal["sha256"] == "483baf80411d2c33d5d71c978dd8aab14e5e11a616f1571dc9a3cae06efcaec0"
    labels = BODY / "restricted/paired-labels.json.gz"
    prep = BODY / "preparation-receipt.json"
    prior_seal = read(BODY / "rank-seal.json")
    assert digest(prep) == prior_seal["preparation_sha256"]
    assert digest(labels) == read(prep)["private_projection_sha256"]["paired-labels.json.gz"]
    ranks = gzip_read(ranked_path)["ranked"]
    cases = gzip_read(labels)
    assert len(cases) == 163
    aggregate = read(ROOT / "aggregate-receipt.json")
    assert aggregate["rank_sha256"] == seal["sha256"]
    results = {}
    for depth in (64,128):
        outcomes, cardinalities = Counter(), []
        paired = {name:Counter() for name in ARMS}
        for case in cases.values():
            views = case["pair"]
            in_union, singles = [],[]
            for view in views:
                by_arm = {method:set(ranks[view["body"]][method][:depth]) for method in ARMS}
                assert all(len(ranked)==depth for ranked in by_arm.values())
                union = set.union(*by_arm.values())
                in_union.append(view["target"] in union)
                cardinalities.append(len(union))
                singles.append({method:view["target"] in by_arm[method] for method in ARMS})
            joint_union = all(in_union)
            joint_methods = {method:all(one[method] for one in singles) for method in ARMS}
            for method, success in joint_methods.items():
                flags = ("both" if success else "union_only") if joint_union else ("method_only" if success else "neither")
                paired[method][flags] += 1
            outcomes.update({"early":in_union[0],"late":in_union[1],"joint":joint_union,
                             "any_single_method_joint":any(joint_methods.values()),
                             "requires_mixing_methods_across_dates":joint_union and not any(joint_methods.values())})
        assert len(cardinalities) == 2*len(cases)
        for method, counts in paired.items():
            assert counts.get("method_only",0)==0
            assert counts["both"]==aggregate["recall_counts"]["body"][method][str(depth)]["joint"]
            assert counts["both"]+counts["union_only"]==outcomes["joint"]
        results[str(depth)]={"union_recall_counts":outcomes,"vs_each_method":paired,
                             "per_request_candidate_count":{"min":min(cardinalities),"median":statistics.median(cardinalities),
                                                            "max":max(cardinalities),"max_possible":3*depth}}
    with output.open("x") as out:
        json.dump({"protocol":"kam-ld06-debian-retrospective-gtr-shortlist-union-v1","rank_sha256":seal["sha256"],
                   "analysis_source_sha256":digest(Path(__file__)),"body_cases":len(cases),
                   "scope":"Per-cutoff union of sealed source-body lexical, dense and hybrid lists; descriptive candidate ceiling at an expanded budget, no fixed-width ranking.",
                   "depth_per_method":results},out,sort_keys=True,indent=2)
        out.write("\n")


if __name__=="__main__":
    assert __debug__
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    main(parser.parse_args().output)
