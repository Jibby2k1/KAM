#!/usr/bin/env python3
"""Distinguish ranking failures from the frozen recognition floor."""

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from run_kam_fed_query_resolution import external, lexical, similarity


def summarize(work, output):
    torch.set_num_threads(1)
    manifest = work/"manifest.json"
    lock = read(manifest)
    prediction = work/"locked-aliased-predictions.json"
    sealed = read(prediction)
    assert sealed["manifest_sha256"]==digest(manifest)
    f = work/"frozen-measure-features.pt"
    assert read(work/"frozen-measure-encoding.json")["sha_features"]==digest(f)
    features = torch.load(f,weights_only=True,map_location="cpu")
    vectors = dict(zip(features["text"],features["features"],strict=True))
    blind = work/"blind-encoding.json"
    assert digest(blind)==lock["blind_sha256"]
    profiles = read(blind)["profiles"]
    batch = external(work,lock,"test","queries")
    labels = external(work,lock,"test","gold")
    test = {}
    for query, gold in zip(batch,labels,strict=True):
        assert query["id"] == gold["id"]
        if query["kind"] in ("alias","unknown","ambiguous-alias"):
            test[query["measure"]] = gold["codes"]
    calibration = work/"fit-calibration-mentions.json"
    assert digest(calibration)==lock["calibration_mentions_sha256"]
    cal = {r["measure"]:r["codes"] for r in read(calibration)["calibration"]}
    summary = {}
    for split, truth in (("calibration",cal),("test",test)):
        profile = profiles[split]
        codes = sorted(profile)
        K = torch.stack([vectors[profile[c]] for c in codes])
        Q = torch.stack([vectors[t] for t in truth])
        rules = sealed["calibration"]
        current = {}
        for method,r in rules.items():
            if method=="lexical":
                scores = np.array([[lexical(t,profile[c]) for c in codes] for t in truth])
            else:
                fit = sealed["learned_scales"].get(method)
                geometry = "radial" if "-radial-" in method else "dot"
                weights = torch.tensor(fit["scale"]) if fit else torch.ones(2,Q.size(-1))
                bias = fit["logistic_bias"]/8 if fit else 0.
                scores = (similarity(Q,K,weights,geometry)+bias).double().numpy()
            targets = list(truth.values())
            is_single = np.array([len(x)==1 for x in targets])
            is_unknown = np.array([not x for x in targets])
            top = scores.max(1)
            accepted = top>=r["knownness_floor"]
            idx = scores.argmax(1)
            maxima = (top[:,None]==scores).sum(1)
            is_right = np.array([len(target)==1 and codes[int(i)] in target
                                 for i,target in zip(idx,targets,strict=True)]) & (maxima==1)
            order = np.argsort(-scores,axis=1,kind="stable")
            top_two = np.array([len(target)==1 and any(codes[i] in target for i in row[:2])
                                for row,target in zip(order,targets,strict=True)])
            asc = top[is_single,None]-top[None,is_unknown]
            current[method] = {
                "distinct_alias_count":int(is_single.sum()),"distinct_unknown_count":int(is_unknown.sum()),
                "ungated_top_one_correct":int(is_right.sum()),"ungated_top_two_correct":int(top_two.sum()),
                "single_alias_past_floor":int((is_single&accepted).sum()),
                "correct_single_alias_past_floor":int((is_right&accepted).sum()),
                "unknown_forms_past_floor":int((is_unknown&accepted).sum()),
                "known_vs_unknown_maximum_auroc":float(((asc>0)+.5*(asc==0)).mean()),
                "known_median_max_score":float(np.median(top[is_single])),
                "unknown_median_max_score":float(np.median(top[is_unknown])),
            }
        summary[split] = current
    write_json(output,{"protocol":"kam-ld12-fed-alias-rank-decomposition-v1","source_sha256":digest(Path(__file__)),
                       "prediction_sha256":digest(prediction),"scope":"diagnostic after the frozen outcome",
                       "metrics":summary})


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    summarize(a.work,a.output)
