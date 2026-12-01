#!/usr/bin/env python3
"""Calibrate alias routes blind to test answers and score exact archive execution."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, words
from kam_math_kl_protocol import write_json
from prepare_kam_fed_query_resolution import CONDITIONS, PROTOCOL, SPLITS, VIEWS, execute, parse_cutoffs, parse_quarter
from prepare_kam_qasper_sufficiency import read

ROUTER = "kam-ld12-fed-alias-route-comparison-v1"
SEEDS = (629101,629141,629163)
ALLOWED_UNKNOWN_ACCEPTANCE = .10
TRAINING_STEPS = 320


def key(text):
    return " ".join(words(text))


def overlap(x,y):
    gain = len(x&y)
    return 2*gain/(len(x)+len(y)) if gain else 0.


def lexical(query, candidate):
    left,right = (key(t) for t in (query,candidate))
    tokens = overlap(set(left.split()),set(right.split()))
    a,b = (" "+v+" " for v in (left,right))
    chars = overlap({a[i:i+3] for i in range(len(a)-2)},{b[i:i+3] for i in range(len(b)-2)})
    return (tokens+chars)/2


def fix_catalog(text, all_profiles):
    normalized = key(text)
    known = tuple(code for code,name in all_profiles.items() if normalized in (key(code),key(name)))
    assert len(known) <= 1
    return known


def midpoints(a):
    points = np.unique(np.asarray(a,dtype=float))
    if not len(points):
        return np.array([0.])
    return np.concatenate(([points[0]-1e-8],(points[:-1]+points[1:])/2,[points[-1]+1e-8]))


def calibrate(scores, expected, inventory):
    masks = np.array([[code in set(row["codes"]) for code in inventory] for row in expected],dtype=bool)
    assert len(scores)==len(expected) and scores.shape==masks.shape and np.isfinite(scores).all()
    count = masks.sum(axis=1)
    known, collisions, unknown = count==1,count>1,count==0
    assert known.any() and collisions.any() and unknown.any()
    best = scores.max(-1)
    floors = midpoints(best)
    allowed = max(int(ALLOWED_UNKNOWN_ACCEPTANCE*unknown.sum()),0)
    floor = max((t for t in floors if (best[unknown]>=t).sum()<=allowed),
                key=lambda t: (int((best[known]>=t).sum()),int((best[collisions]>=t).sum()),-t))
    supported = best>=floor
    deficit = best[:,None]-scores
    gaps = np.unique(np.concatenate(([0.],midpoints(deficit[supported].ravel()))))
    gaps = gaps[gaps>=0]
    def outcome(gap):
        selected = (deficit<=gap) & supported[:,None]
        exact = (selected==masks).all(axis=1)
        return int(exact[known].sum()),int(exact[collisions].sum())
    def objective(gap):
        a,b = outcome(gap)
        return ((a/known.sum()+b/collisions.sum())/2,a,-float(gap))
    gap = max(gaps,key=objective)
    a,b = outcome(gap)
    return {"knownness_floor":float(floor),"membership_band":float(gap),
            "distinct_single":int(known.sum()),"distinct_ambiguous":int(collisions.sum()),
            "distinct_unknown":int(unknown.sum()),"accepted_unknown":int(supported[unknown].sum()),
            "exact_single":a,"exact_ambiguous":b}


def select(scores, inventory, thresholds):
    ceiling = float(scores.max())
    if ceiling < thresholds["knownness_floor"]:
        return ()
    return tuple(code for code, score in zip(inventory,scores,strict=True)
                 if ceiling-float(score) <= thresholds["membership_band"])


def fit_scales(q, k, expected, seed, geometry):
    import torch

    rng = torch.Generator().manual_seed(seed)
    weight = torch.nn.Parameter(torch.randn((2,q.size(-1)),generator=rng)*.01)
    bias = torch.nn.Parameter(torch.tensor(-3.))
    optimizer = torch.optim.AdamW((weight,bias),lr=.015,weight_decay=.01)
    target = torch.as_tensor(expected,dtype=torch.bool)
    assert target.any() and (~target).any()
    for _ in range(TRAINING_STEPS):
        optimizer.zero_grad(set_to_none=True)
        gain = 1.+.5*weight.tanh()
        output = similarity(q,k,gain,geometry)*8 + bias
        loss = (torch.nn.functional.softplus(-output[target]).mean()+
                torch.nn.functional.softplus(output[~target]).mean())*.5
        (loss+.10*(gain-1).square().mean()).backward()
        optimizer.step()
    return 1.+.5*weight.detach().tanh(), float(bias.detach())


def similarity(q,k,scales,geometry):
    q,k = q*scales[0],k*scales[1]
    out = q@k.T
    if geometry=="radial":
        out = out - .5*(q.square().sum(-1)[:,None]+k.square().sum(-1)[None,:])+1.
    return out


def external(work, lock, split, part):
    f = work/f"{split}-{part}.json"
    k = {"queries":"query","stores":"store","gold":"gold"}[part]
    assert digest(f) == lock["splits"][split][k+"_sha256"]
    return read(f)


def predict(work):
    import torch

    torch.set_num_threads(1)
    manifest, input_file, labels = (work/p for p in ("manifest.json","blind-encoding.json","fit-calibration-mentions.json"))
    lock, inputs = read(manifest),read(input_file)
    assert lock["protocol"]==PROTOCOL and lock["blind_sha256"]==digest(input_file)
    assert lock["calibration_mentions_sha256"]==digest(labels) and not lock["test_outcomes_in_gpu_inputs"]
    fit_labels = read(labels)
    receipt, vector_file = (work/p for p in ("frozen-measure-encoding.json","frozen-measure-features.pt"))
    enc = read(receipt)
    assert enc["freeze_sha256"]==digest(manifest) and enc["sha_features"]==digest(vector_file)
    assert not enc["outcomes_and_numeric_payloads_loaded"]
    encoded = torch.load(vector_file,weights_only=True,map_location="cpu")
    vectors = dict(zip(encoded["text"],encoded["features"],strict=True))
    D = encoded["features"].size(1)
    profiles = inputs["profiles"]
    series = {split:sorted(profiles[split]) for split in SPLITS}
    K = {p:torch.stack([vectors[profiles[p][code]] for code in series[p]]) for p in SPLITS}
    F = {p:torch.stack([vectors[row["measure"]] for row in fit_labels[p]]) for p in SPLITS[:2]}
    expected = [[code in row["codes"] for code in series["fit"]] for row in fit_labels["fit"]]
    assert (similarity(F["fit"],K["fit"],torch.ones(2,D),"dot")
            -similarity(F["fit"],K["fit"],torch.ones(2,D),"radial")).abs().max().item()<2e-6
    fits = {}
    for seed in SEEDS:
        for geometry in ("dot","radial"):
            w,b = fit_scales(F["fit"],K["fit"],expected,seed,geometry)
            fits[f"scaled-{geometry}-{seed}"] = (geometry,w,b)
    methods = ("lexical", "frozen-cosine", *fits)
    calibrate_profiles = profiles["calibration"]
    test_profiles = profiles["test"]
    calibration_inputs = [r["measure"] for r in fit_labels["calibration"]]

    def score(name, text, split):
        if name=="lexical":
            return np.asarray([[lexical(t,profiles[split][c]) for c in series[split]] for t in text])
        W = torch.stack([vectors[t] for t in text])
        geometry, weights, bias = fits.get(name,("dot",torch.ones(2,D),0.))
        return (similarity(W,K[split],weights,geometry)+bias/8).double().numpy()

    gates = {method:calibrate(score(method,calibration_inputs,"calibration"),
                              fit_labels["calibration"],series["calibration"]) for method in methods}
    # Published names are resolved by the same exact registry before learned backoffs.
    assert all(not fix_catalog(text,calibrate_profiles) for text in calibration_inputs)
    query = external(work,lock,"test","queries")
    labels = sorted({r["measure"] for r in query})
    decisions, timings = {}, {}
    for method in (*methods,"exact-name"):
        start = perf_counter()
        current = {text:fix_catalog(text,test_profiles) for text in labels}
        unresolved = [t for t in labels if not current[t]]
        if method!="exact-name":
            scores = score(method,unresolved,"test")
            current.update((t,select(row,series["test"],gates[method]))
                           for t,row in zip(unresolved,scores,strict=True))
        timings[method] = perf_counter()-start
        decisions[method] = dict(current)
    out = work/"locked-aliased-predictions.json"
    write_json(out, {"protocol":ROUTER,"runner_sha256":digest(Path(__file__)),
                     "manifest_sha256":digest(manifest),"encoding_receipt_sha256":digest(receipt),
                     "assumed_given_measure_span_and_date_fields":True,
                     "test_numeric_values_or_answers_loaded":False,"calibration":gates,
                     "seeds":SEEDS,"training_steps":TRAINING_STEPS,
                     "learned_parameters_per_seed":2*D+1,"learned_scales":{
                         name:{"scale":w.tolist(),"logistic_bias":b} for name,(_,w,b) in fits.items()},
                     "decisions":decisions,"timing_unique_mentions_cpu_seconds":timings})


def summarize(work, output):
    m = work/"manifest.json"
    f = work/"locked-aliased-predictions.json"
    lock,pred = read(m),read(f)
    assert pred["protocol"]==ROUTER and pred["runner_sha256"]==digest(Path(__file__))
    assert pred["manifest_sha256"]==digest(m) and not pred["test_numeric_values_or_answers_loaded"]
    data = external(work,lock,"test","queries")
    labels = external(work,lock,"test","gold")
    stores = external(work,lock,"test","stores")
    outcomes, alias_sets = {}, {}
    arrays = {}
    for method,mapping in pred["decisions"].items():
        cells, details, distinct = {name:Counter() for name in CONDITIONS}, {}, {}
        for row,gold in zip(data,labels,strict=True):
            assert row["id"]==gold["id"]
            bucket = cells[row["kind"]]
            observation = parse_quarter(row["observed"])
            cutoffs = parse_cutoffs(observation,row["available_by"])
            assert observation==gold["obs"] and tuple(gold["cutoffs"])==cutoffs
            values = []
            guess = mapping[row["measure"]]
            accepted_any = False
            bucket["requests"] += 1
            bucket["series_set_exact"] += sorted(guess)==gold["codes"]
            bucket["series_present"] += bool(guess)
            bucket["series_overlapping_truth"] += bool(set(guess).intersection(gold["codes"]))
            distinct[row["measure"]] = (sorted(guess)==gold["codes"],bool(guess))
            for view in VIEWS:
                found = execute(stores[row["episode"]][view],guess,(observation,),cutoffs)
                answer = list(found[:3])+[found[-1]] if found else None
                known = gold["result"][view]
                accepted_any |= answer is not None
                values.append(answer==known)
                bucket[view+"_record_exact"] += answer==known
                bucket[view+"_value_exact"] += (answer[-1] if answer else None)==(known[-1] if known else None)
                bucket[view+"_false_accept"] += answer is not None and known is None
                bucket[view+"_false_abstain"] += answer is None and known is not None
            bucket["joint_before_after"] += all(values[:2])
            bucket["joint_with_sham"] += all(values)
            bucket["any_view_accepted"] += accepted_any
            details[row["id"]] = bool(all(values[:2]))
        outcomes[method] = {kind:dict(v) for kind,v in cells.items()}
        alias_sets[method] = {text:{"exact":result[0],"any_set":result[1]} for text,result in distinct.items()}
        primary = [(row,gold) for row,gold in zip(data,labels,strict=True) if row["kind"]=="alias"]
        arrays[method] = np.asarray([details[row["id"]] for row,_ in primary])
    rng = np.random.default_rng(629173)
    by_series = [gold["codes"][0] for _,gold in primary]
    by_mention = [row["measure"] for row,_ in primary]
    def interval(diff, grouping):
        groups, refs = np.unique(grouping,return_inverse=True)
        weights = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)[:,refs]
        totals = weights.sum(1)
        return np.quantile((weights@diff)/totals,[.025,.975]).tolist()
    groups = {"lexical":arrays["lexical"],"frozen-cosine":arrays["frozen-cosine"]}
    for geometry in ("dot","radial"):
        groups[geometry] = np.stack([arrays[f"scaled-{geometry}-{seed}"] for seed in SEEDS]).mean(0)
    pairs = {}
    for change,old in (("radial","dot"),("dot","frozen-cosine"),("radial","frozen-cosine"),
                       ("frozen-cosine","lexical")):
        diff = groups[change].astype(float)-groups[old]
        pairs[change+"_minus_"+old] = {"change":float(diff.mean()),"ci95_by_series":interval(diff,by_series),
                                        "ci95_by_mention":interval(diff,by_mention)}
    write_json(output,{"protocol":ROUTER,"test_queries":len(data),"unique_primary_alias_forms":len(set(by_mention)),
                       "primary":"alias joint dated record in before and after","claims_conditional_on_fitted_seeds":True,
                       "comparisons":pairs,"joint_record_primary_rate":{k:float(v.mean()) for k,v in groups.items()},
                       "outcomes_by_condition":outcomes,"labeled_measure_sets":alias_sets,
                       "calibration":pred["calibration"],
                       "profile_unique_mentions_cpu_seconds":pred["timing_unique_mentions_cpu_seconds"],
                       "freeze_sha256":digest(m),"prediction_sha256":digest(f)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("predict","score"))
    p.add_argument("work",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.phase=="predict":
        predict(a.work)
    else:
        summarize(a.work,a.output)
