"""Deterministic ContractNLI frozen-feature learner and strong inexpensive baselines."""
import hashlib
from math import fsum

import numpy as np
import torch

from e424_model import (CONTROL, FROZEN, PRIOR, TRUE, Panel, Ranker, Schedule, positive_nll,
                        rng, score_panel, stable_ranks, torch_policy, update_tape)
from e424_io import digest, encode, need
from e426_model import (LAMBDAS, constrained_optimum, cosine_logits, linear_score)


SCHEDULE = Schedule(seeds=(430013, 430031, 430043, 430057, 430069))
FITTED = (TRUE, CONTROL, PRIOR)
PLAIN = ("frozen_cosine", "bm25", "template_position", "hybrid")
BINS = 5


def split_position(positions, width):
    return np.minimum(BINS - 1, BINS * positions // width)


def keys_from_sequences(tokens, indptr):
    return tuple(hashlib.sha256(tokens[a:b].astype("<i4", copy=False).tobytes()).hexdigest()
                 for a, b in zip(indptr[:-1], indptr[1:], strict=True))


def permuted_support(corpus, seed):
    labels, observed, coincident, forced, pools = [], 0, 0, 0, 0
    for ordinal, (size, gold) in enumerate(zip(corpus.sizes, corpus.supports, strict=True)):
        group = split_position(np.arange(size, dtype=np.int64), size)
        old = np.bincount(group[list(gold)], minlength=BINS)
        new = []
        for bin_index, count in enumerate(old):
            if count == 0:
                continue
            pool = np.flatnonzero(group == bin_index)
            need(count <= len(pool), "e430-damaged-position-bin")
            draw = rng(seed, "e430-permuted-support-bin", ordinal, bin_index).permutation(pool)[:count].tolist()
            new.extend(draw)
            forced += int(count) if count == len(pool) else 0
            pools += 1
        need(np.array_equal(np.bincount(group[new], minlength=BINS), old), "e430-null-bin-budget")
        coincident += len(set(new).intersection(gold))
        observed += len(gold)
        labels.append(tuple(sorted(new)))
    return tuple(labels), {"seed":seed, "annotations":observed, "chance_overlaps":coincident,
                           "forced_positive_positions":forced, "positive_query_bins":pools}


def position_prior(corpus, templates):
    table = {t: np.zeros((2, BINS),dtype=np.int64) for t in templates}
    pooled = np.zeros((2,BINS),dtype=np.int64)
    for query, size, gold in zip(corpus.qref, corpus.sizes, corpus.supports, strict=True):
        group = split_position(np.arange(size, dtype=np.int64), size)
        counts = np.stack((np.bincount(group, minlength=BINS),
                           np.bincount(group[list(gold)], minlength=BINS)))
        table[templates[int(query)]] += counts
        pooled += counts
    def odds(x):
        return np.log((x[1] + 1.) / (x[0] - x[1] + 1.)).tolist()
    return {"by_template":{k:odds(v) for k,v in table.items()}, "pooled":odds(pooled)}


def position_logits(corpus, templates, prior):
    scores = np.empty(int(corpus.offsets[-1]), dtype=np.float64)
    for query, lo, hi in zip(corpus.qref, corpus.offsets[:-1], corpus.offsets[1:], strict=True):
        template = templates[int(query)]
        odds = np.asarray(prior["by_template"].get(template, prior["pooled"]),dtype=np.float64)
        need(odds.shape == (BINS,) and np.isfinite(odds).all(), "e430-prior-array")
        scores[lo:hi] = odds[split_position(np.arange(hi-lo,dtype=np.int64), hi-lo)]
    return scores


def row_metrics(corpus, scores):
    order = stable_ranks(scores, corpus.offsets)
    summaries = {key:[] for key in ("complete3","complete5","recall3","recall5","map","positive_nll")}
    for i, target in enumerate(corpus.supports):
        lo, hi = corpus.offsets[i:i+2]
        ranked = order[lo:hi]
        hits = np.isin(ranked, target)
        at_ranks = np.flatnonzero(hits) + 1
        need(len(at_ranks)==len(target), "e430-ranking-support-census")
        summaries["map"].append(float(np.mean(np.arange(1,len(at_ranks)+1)/at_ranks)))
        for k in (3,5):
            found = int(hits[:k].sum())
            summaries[f"recall{k}"].append(found/len(target))
            summaries[f"complete{k}"].append(found==len(target))
        local = scores[lo:hi].astype(np.float64)
        peak = float(local.max())
        summaries["positive_nll"].append(float(peak + np.log(np.exp(local-peak).sum()) -
                                               local[list(target)].mean()))
    return {m:fsum(ordered)/len(ordered) for m,ordered in summaries.items()}


def design(corpus, templates, source_lexical, prior):
    raw = source_lexical.copy()
    for lo, hi in zip(corpus.offsets[:-1], corpus.offsets[1:], strict=True):
        row = raw[lo:hi]
        minimum, maximum = float(row.min()), float(row.max())
        row[:] = 0. if maximum==minimum else (row-minimum)/(maximum-minimum)
    features = np.column_stack((cosine_logits(corpus), raw, position_logits(corpus, templates, prior)))
    need(np.isfinite(features).all(), "e430-design-finite")
    return features


def tune_order(records, rate, age):
    return (-fsum(z["map"] for z in records), -fsum(z["complete5"] for z in records),
             fsum(z["positive_nll"] for z in records), rate, age)


def fit_models(fit_box, tune_box, schedule, device):
    fit, ft, fit_lex = fit_box
    tune, tt, tune_lex = tune_box
    need(set(fit.groups).isdisjoint(tune.groups),"e430-component-overlap")
    torch_policy()
    training, development = Panel(fit,device), Panel(tune,device)
    metrics_by, all_states, null, exposure = {}, {}, [], []
    prior = position_prior(fit,ft)
    feature_fit, feature_tune = design(fit,ft,fit_lex,prior), design(tune,tt,tune_lex,prior)
    blend_runs = []
    for penalty in LAMBDAS:
        weights, cert = constrained_optimum(feature_fit,fit.offsets,fit.supports,penalty)
        metrics = row_metrics(tune, linear_score(feature_tune,weights))
        blend_runs.append({"lambda":penalty,"weights":weights.tolist(),**cert,**metrics})
    hybrid = min(blend_runs,key=lambda value: tune_order([value],-value["lambda"], 0))
    for seed in schedule.seeds:
        shuffled, count = permuted_support(fit,seed)
        null.append(count)
        tape = update_tape(fit.scope.questions,schedule,seed)
        exposure.append({"seed":seed,"updates":len(tape),"queries_exposed":sum(map(len,tape)),
                         "update_tape_sha256":digest(encode([rows.tolist() for rows in tape]))})
        for rate in schedule.rates:
            for arm in FITTED:
                labels = shuffled if arm==CONTROL else fit.supports
                model = Ranker(arm,seed,schedule,device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=rate,betas=(.9,.98),
                                              eps=1e-8,weight_decay=.01,foreach=False,fused=False)
                for age, rows in enumerate(tape,1):
                    q,k,kinds,live,positive = training.training_batch(rows,labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss = positive_nll(model(q,k,kinds),live,positive)
                    loss.backward()
                    optimizer.step()
                    if age in schedule.ages:
                        idx=(arm,seed,rate,age)
                        all_states[idx] = model.checkpoint()
                        metrics_by[idx] = row_metrics(tune,score_panel(model,development,schedule.batch))
    choices={}
    for arm in (TRUE, PRIOR):
        ranks=[tune_order([metrics_by[arm,s,rate,age] for s in schedule.seeds],rate,age)
               for rate in schedule.rates for age in schedule.ages]
        _,_,_,rate,age=min(ranks)
        choices[arm]={"rate":rate,"age":age}
    choices[CONTROL]=choices[TRUE].copy()
    checkpoints = {(arm,seed):all_states[arm,seed,choices[arm]["rate"],choices[arm]["age"]]
                   for arm in FITTED for seed in schedule.seeds}
    notes={"matched_exposure":exposure,"null_position_bin_audit":null,"choices":choices,"hybrid_grid":blend_runs,
           "hybrid_weights":hybrid["weights"],"hybrid_lambda":hybrid["lambda"],"position_prior":prior,"tuning_grid":[
           {"arm":a,"seed":s,"rate":r,"age":t,**m} for (a,s,r,t),m in metrics_by.items()]}
    return notes, checkpoints


def score_suite(box, fit_receipt, states, schedule, device):
    corpus, templates, lexical=box
    torch_policy()
    reference=Panel(corpus,device)
    y = design(corpus,templates,lexical,fit_receipt["position_prior"])
    plain = (y[:,0], lexical, y[:,2], linear_score(y,np.asarray(fit_receipt["hybrid_weights"],dtype=np.float64)))
    arms = [{"arm":name,"seed":0} for name in PLAIN]
    scores = list(plain)
    for model in FITTED:
        for seed in schedule.seeds:
            arms.append({"arm":model,"seed":seed})
            arch=Ranker(model,seed,schedule,device,states[model,seed])
            scores.append(score_panel(arch,reference,schedule.batch))
    values=np.stack(scores).astype(np.float64,copy=False)
    rank=np.stack([stable_ranks(row,corpus.offsets) for row in values])
    need(values.shape == rank.shape == (len(arms), len(corpus.kref)), "e430-rank-output-roster")
    return arms, values, rank
