#!/usr/bin/env python3
"""Report paired reader diagnostics with country and month resampling."""

import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_revision_update_reader import POLICIES, PROTOCOL, VIEWS, identity, parse
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

REPLICATES = 10000


def block_draw(labels, rng):
    groups, index = np.unique(labels, return_inverse=True)
    count = len(groups)
    prob = np.full(count, 1/count)
    return rng.multinomial(count, prob, size=REPLICATES)[:, index], count


def analyze(work, oracle, output):
    manifest, lock = identity(work)
    assert digest(oracle) == lock["sealed_oracle_sha256"]
    raw = work / "revision-reader-dev-predictions.json"
    scored = read(raw)
    assert scored["protocol"] == PROTOCOL and scored["manifest_sha256"] == digest(manifest)
    labels = {row["id"]: row["answers"] for row in read(oracle)}
    predictions = {}
    for row in scored["rows"]:
        key = (row["id"], row["policy"], row["view"])
        assert key not in predictions
        predictions[key] = parse(row["completion"])[1]
    assert len(predictions) == lock["presentations"]
    ids = sorted(labels)
    pieces = [cid.rsplit("-",3) for cid in ids]
    countries = [fields[1] for fields in pieces]
    months = [f"{fields[2]}-{fields[3]}" for fields in pieces]
    indicators = [fields[0] for fields in pieces]
    all_scores = {}
    for policy in POLICIES:
        arr = np.asarray([[predictions[cid, policy, "shared" if policy=="suffix-only" else view] ==
                           Decimal(labels[cid][view]) for view in VIEWS] for cid in ids], dtype=bool)
        all_scores[policy] = arr
    assert all_scores["suffix-only"][:, :2].all(axis=1).sum() == 0
    columns = {}
    for policy, flags in all_scores.items():
        columns[f"{policy}_before"] = flags[:,0].astype(float)
        columns[f"{policy}_after"] = flags[:,1].astype(float)
        columns[f"{policy}_sham"] = flags[:,2].astype(float)
        columns[f"{policy}_before_after"] = flags[:,:2].all(axis=1).astype(float)
        columns[f"{policy}_all_three"] = flags.all(axis=1).astype(float)
    pair_effect = columns["full-permuted_before_after"]-columns["full-ordered_before_after"]
    columns["permuted_minus_ordered_pair"] = pair_effect
    columns["sham_minus_before_permuted"] = columns["full-permuted_sham"]-columns["full-permuted_before"]
    rng = np.random.default_rng(584919)
    by_country, n_country = block_draw(countries,rng)
    by_month, n_month = block_draw(months,rng)
    effects = np.stack(list(columns.values()),axis=1)
    variants = {"countries": by_country, "months": by_month, "countries_and_months": by_country*by_month}
    intervals, counts = {}, {}
    for resampled, weights in variants.items():
        counts[resampled] = int((weights.sum(axis=1)>0).sum())
        weights = weights[weights.sum(axis=1)>0].astype(float)
        estimates = (weights @ effects)/weights.sum(axis=1)[:,None]
        intervals[resampled] = np.quantile(estimates, (.025,.975),axis=0).T.tolist()
    rows = {name: {"point": float(vec.mean()), "intervals": {v: b[i] for v,b in intervals.items()}}
            for i,(name,vec) in enumerate(columns.items())}
    stratum = {key: {"n": int(sum(i==key for i in indicators)),
                    "permuted_joint": int(sum(i==key and hit for i,hit in
                                          zip(indicators, columns["full-permuted_before_after"], strict=True)))}
               for key in sorted(set(indicators))}
    variance = float(pair_effect.var(ddof=1))
    sensitivity = {str(d):int(np.ceil(7.848879*variance/d**2)) for d in (.025,.05,.10)}
    write_json(output, {
        "protocol": "kam-ld12-revision-reader-block-sensitivity-v1", "manifest_sha256":digest(manifest),
        "completion_sha256":digest(raw), "script_sha256":digest(Path(__file__)), "cases":len(ids),
        "country_blocks": n_country, "month_blocks": n_month, "effective_draws":counts,
        "measurements":rows, "indicator_subgroups": stratum,
        "planning_iid_cases_from_permutation_variance_only":sensitivity,
        "permutation_case_difference_variance":variance,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("work","oracle","output"):
        ap.add_argument(key,type=Path)
    a = ap.parse_args()
    analyze(a.work,a.oracle,a.output)
