"""Cross-check the SemEval count-only result with exhaustive duplicate and binary matching solvers."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from capacity import A, B, SCOUT_RELATIONS, decode, form_components, sha, similar_pairs, zip_read


def near_brute(rows):
    counters = [Counter(zip(row, row[1:])) for row in rows]
    sizes = [sum(counts.values()) for counts in counters]
    candidates = set()
    for i,j in itertools.combinations(range(len(rows)),2):
        left_size,right_size = sizes[i],sizes[j]
        if min(left_size,right_size) < 4 or 10*min(left_size,right_size) < 9*max(left_size,right_size):
            continue
        num = sum((counters[i] & counters[j]).values())
        den = left_size + right_size - num
        if 10*num >= 9*den:
            candidates.add((i,j))
    return candidates


def solve_cardinality(groups):
    signatures = [{role: {row.bin for row in rows if row.direction == role} for role in (A,B)} for rows in groups]
    edges = [(i,j) for i,j in itertools.combinations(range(len(signatures)),2)
             if signatures[i][A] & signatures[j][B] or signatures[i][B] & signatures[j][A]]
    endpoints = np.array(edges,dtype=np.int32).ravel()
    indexes = np.repeat(np.arange(len(edges),dtype=np.int32),2)
    incidence = coo_array((np.ones(len(indexes)),(endpoints,indexes)),shape=(len(groups),len(edges))).tocsc()
    c = -np.ones(len(edges))
    budget = LinearConstraint(incidence,0,1)
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads', category=RuntimeWarning)
        result = milp(c,integrality=np.ones(len(edges)),bounds=Bounds(0,1),constraints=budget,options={'threads':1})
    assert result.success and result.mip_gap <= 1e-10
    assert abs(result.fun-round(result.fun)) <= 1e-10
    x = np.rint(result.x)
    assert np.all((incidence @ x) <= 1) and np.all((x==0)|(x==1))
    return int(sum(x)),len(edges)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--aggregate',type=Path,required=True)
    args = p.parse_args()
    aggregate = json.loads(args.aggregate.read_bytes())
    train,notice = zip_read(args.archive)
    assert sha(train) == aggregate['source']['train_sha256'] and sha(notice) == aggregate['source']['notice_sha256']
    records,_ = decode(train)
    masked = [record.masked for record in records]
    brute = near_brute(masked)
    assert len(brute) == aggregate['group_join_counts']['masked_near'] and brute == set(similar_pairs(masked))
    groups,_ = form_components(records)
    for family in SCOUT_RELATIONS:
        pure = [rows for rows in groups.values() if {row.relation for row in rows} == {family}]
        independent = solve_cardinality(pure)
        assert independent == (aggregate['families'][family]['maximum_disjoint_matched_pairs'],aggregate['families'][family]['component_matching_edges'])
    print('Exhaustive masked-near coincidence and binary maximum-cardinality verification passed for all four families.')


if __name__ == '__main__':
    main()
