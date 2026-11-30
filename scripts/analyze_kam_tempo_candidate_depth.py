#!/usr/bin/env python3
"""Decompose fixed TEMPO ranking misses into pool coverage and selection."""

import argparse
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path
from random import Random

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-tempo-exact-dense-lexical-coverage-frontier-v1"
DOMAINS = ("history", "hsm", "travel")
SCOPES = ("full-corpus", "publisher-filter")
BUDGETS = (10, 20, 30, 40, 60, 80)


def interleave(a, b):
    rank = (x for pair in zip_longest(a, b) for x in pair if x is not None)
    return list(dict.fromkeys(rank))


def minimum_cover(steps, documents):
    target = (1 << len(steps)) - 1
    states = {0: 0}
    signatures = {sum(1 << i for i, group in enumerate(steps) if doc in group) for doc in documents}
    for mask in signatures - {0}:
        before = dict(states)
        for old, length in before.items():
            together = old | mask
            states[together] = min(states.get(together, length+1), length+1)
    return states.get(target)


def fixture():
    gen = Random(980313)
    for _ in range(512):
        n = gen.randrange(1, 8)
        steps = [{i for i in range(n) if gen.randrange(2)} for _ in range(gen.randrange(1, 5))]
        docs = list(range(n))
        brute = next((k for k in range(n+1) if any(all(set(used) & group for group in steps)
                          for used in combinations(docs,k))), None)
        assert minimum_cover(steps, docs) == brute
    return 512


def summarize(work, output):
    parent = work/"tempo-dense-summary.json"
    previous = read(parent)
    raw = {}
    by_domain = {}
    for domain in DOMAINS:
        path = work/f"tempo-{domain}-dense.json"
        raw[path.stem] = digest(path)
        assert raw[path.stem] == previous["raw_sha256"][path.stem]
        packet = read(path)
        cases = [r for r in packet["rows"] if r["steps"]]
        scopes = {}
        for scope in SCOPES:
            benchmark = previous["domains"][domain]["scope"][scope]["step"]
            assert len(cases) == benchmark["questions"]
            rows = []
            for case in cases:
                ranks = case["ranks"][scope]
                gold = list(map(set,case["steps"]))
                merged = interleave(ranks["lexical"],ranks["dense"])
                reference = minimum_cover(gold,ranks["rrf"][:10])
                assert (reference is not None) == case["measures"][scope]["rrf"]["10"]["all_steps"]
                solo = [minimum_cover(gold,ranks[a]) is not None for a in ("lexical","dense")]
                record = {"id":case["id"],"fused_top10_covered":reference is not None,
                          "solo_top40_complete":{"lexical":solo[0],"dense":solo[1]},"step_count":len(gold),
                          "merged_candidate_count":len(merged),"oracle":{str(k):minimum_cover(gold,merged[:k]) for k in BUDGETS}}
                full = record["oracle"]["80"]
                assert (full is not None)==case["measures"][scope]["top40_union"]["all_steps"]
                assert full is None or full <= len(gold) <= 4
                assert not any(solo) or full is not None
                rows.append(record)
            totals = {str(k):sum(r["oracle"][str(k)] is not None for r in rows) for k in BUDGETS}
            assert list(totals.values())==sorted(totals.values())
            baseline=sum(r["fused_top10_covered"] for r in rows)
            covered=Counter(str(r["oracle"]["80"]) for r in rows if r["oracle"]["80"] is not None)
            missing=len(rows)-totals["80"]
            ordering=totals["80"]-baseline
            just_union=sum(not any(r["solo_top40_complete"].values()) and r["oracle"]["80"] is not None for r in rows)
            rng=np.random.default_rng(288172)
            draws=rng.integers(len(rows),size=(10000,len(rows)))
            ref=np.asarray([r["fused_top10_covered"] for r in rows],dtype=float)
            paired={}
            for k in BUDGETS:
                got=np.asarray([r["oracle"][str(k)] is not None for r in rows],dtype=float)
                diff=got-ref
                paired[str(k)]={"lift":float(diff.mean()),"paired95":np.quantile(diff[draws].mean(axis=1),(.025,.975)).tolist()}
            scopes[scope]={"queries":len(rows),"rrf_top10_hits":baseline,"oracle_hits":totals,
                           "absent_step_failures":missing,"candidate_present_order_failures":ordering,
                           "needs_both_lists":just_union,"minimum_cover_histogram_at_80":dict(covered),
                           "median_distinct_candidates":int(np.median([r["merged_candidate_count"] for r in rows])),
                           "paired_oracle_lift":paired,"records":rows}
        by_domain[domain]=scopes
    write_json(output,{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"parent_sha256":digest(parent),
                       "raw_sha256":raw,"exhaustive_fixture_checks":fixture(),"domains":by_domain})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    summarize(a.work,a.output)
