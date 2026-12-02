"""Matched FP32 low-rank ranking and strictly monotone tune-only lexical fusion."""
from math import fsum

import numpy as np
import torch

from e424_io import digest, encode, need
from e424_model import (CONTROL, FROZEN, PRIOR, TRUE, Panel, Ranker, Schedule, positive_nll, rng,
                        score_panel, stable_ranks, torch_policy, update_tape)


SCHEDULE = Schedule(seeds=(441013, 441031, 441043, 441057, 441069))
PLAIN = (FROZEN, "bm25", "hybrid")
FITTED = (TRUE, CONTROL, PRIOR)
WEIGHTS = (.05, .10, .20, .35, .50, .65, .80, .90, .95)
BINS = 5


def arms(schedule=SCHEDULE):
    return [{"arm": arm, "seed": 0} for arm in PLAIN] + [
        {"arm": arm, "seed": seed} for arm in FITTED for seed in schedule.seeds]


def position_bins(size):
    return np.minimum(BINS - 1, BINS * np.arange(size, dtype=np.int64) // size)


def matched_null(corpus, seed):
    labels, total, overlap, forced, matches = [], 0, 0, 0, 0
    for ordinal, (size, support) in enumerate(zip(corpus.sizes, corpus.supports, strict=True)):
        pos = position_bins(size)
        want = np.bincount(pos[list(support)], minlength=BINS)
        alternative = []
        for slot, count in enumerate(want):
            if count:
                available = np.flatnonzero(pos == slot)
                need(len(available) >= count, "matched-null-bin-capacity")
                alternative.extend(rng(seed, "e441-null-position", ordinal, slot)
                                   .permutation(available)[:count].tolist())
                forced += int(count) if count == len(available) else 0
        chosen = tuple(sorted(alternative))
        need(len(chosen) == len(support) and np.array_equal(np.bincount(pos[alternative], minlength=BINS), want),
             "matched-null-bin-replay")
        matches += int(chosen == support)
        overlap += len(set(chosen).intersection(support))
        total += len(support)
        labels.append(chosen)
    return tuple(labels), {"seed": seed, "positive_positions": total, "exact_overlap_positions": overlap,
                           "forced_bin_positive_positions": forced, "unchanged_query_support_sets": matches,
                           "assignment_sha256": digest(encode(labels))}


def row_metrics(corpus, scores):
    ranked = stable_ranks(scores, corpus.offsets)
    sums = {"map": [], "complete5": [], "positive_nll": []}
    for lo, hi, support in zip(corpus.offsets[:-1], corpus.offsets[1:], corpus.supports, strict=True):
        inclusive_rank = np.flatnonzero(np.isin(ranked[lo:hi], support)) + 1
        need(len(inclusive_rank) == len(support), "list-support-geometry")
        vals = scores[lo:hi].astype(np.float64)
        peak = float(vals.max())
        sums["map"].append(float(np.mean(np.arange(1, len(support) + 1) / inclusive_rank)))
        sums["complete5"].append(bool(inclusive_rank[-1] <= 5))
        sums["positive_nll"].append(float(peak + np.log(np.exp(vals - peak).sum()) - vals[list(support)].mean()))
    return {k: fsum(values) / len(values) for k, values in sums.items()}


def minmax(values, offsets):
    out = values.astype(np.float64, copy=True)
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        row = out[a:b]
        lo, hi = row.min(), row.max()
        row[:] = (row - lo) / (hi - lo) if lo < hi else 0.
    return out


def hybrid(cosine, lexical, offsets, dense_weight):
    need(dense_weight in WEIGHTS, "unregistered-hybrid-weight")
    return 20. * (dense_weight * minmax(cosine, offsets)
                  + (1. - dense_weight) * minmax(lexical, offsets))


def select_hybrid(dense_tune, lexical, corpus):
    candidates = []
    for w in WEIGHTS:
        m = row_metrics(corpus, hybrid(dense_tune, lexical, corpus.offsets, w))
        candidates.append({"dense_weight": w, **m})
    best = min(candidates, key=lambda x: (-x["map"], -x["complete5"], x["positive_nll"],
                                          abs(x["dense_weight"] - .50), x["dense_weight"]))
    return candidates, best["dense_weight"]


def choose(grid, arm, schedule):
    return min(
        ((rate, age) for rate in schedule.rates for age in schedule.ages),
        key=lambda x: (*choice_key([grid[arm, s, x[0], x[1]] for s in schedule.seeds]), *x),
    )


def choice_key(records):
    return (-fsum(z["map"] for z in records), -fsum(z["complete5"] for z in records),
            fsum(z["positive_nll"] for z in records))


def fit_models(fit, tuning, tune_lexical, device, schedule=SCHEDULE):
    need(set(fit.groups).isdisjoint(tuning.groups), "fit-tuning-component-overlap")
    torch_policy()
    p_train, p_tune = Panel(fit, device), Panel(tuning, device)
    frozen = Ranker(FROZEN, 0, schedule, device)
    frozen_tune = score_panel(frozen, p_tune, schedule.batch)
    hybrid_grid, alpha = select_hybrid(frozen_tune, tune_lexical, tuning)
    values, states, audits, exposure = {}, {}, [], []
    for seed in schedule.seeds:
        permuted, audit = matched_null(fit, seed)
        audits.append(audit)
        tape = update_tape(fit.scope.questions, schedule, seed)
        exposure.append({"seed": seed, "updates": len(tape), "queries_exposed": sum(map(len, tape)),
                         "ordered_tape_sha256": digest(encode([batch.tolist() for batch in tape]))})
        for rate in schedule.rates:
            base = None
            for arm in FITTED:
                model = Ranker(arm, seed, schedule, device)
                if arm == TRUE:
                    base = model.checkpoint()
                    need(not np.any(base["v"]), "zero-initial-residual")
                elif arm == CONTROL:
                    initial = model.checkpoint()
                    need(all(np.array_equal(initial[k], v) for k, v in base.items()), "matched-initialization")
                optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(.9, .98),
                                              eps=1e-8, weight_decay=.01, foreach=False, fused=False)
                labels = permuted if arm == CONTROL else fit.supports
                for age, batch in enumerate(tape, start=1):
                    q, k, kinds, valid, positive = p_train.training_batch(batch, labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss = positive_nll(model(q, k, kinds), valid, positive)
                    loss.backward()
                    optimizer.step()
                    if age in schedule.ages:
                        idx = (arm, seed, rate, age)
                        values[idx] = row_metrics(tuning, score_panel(model, p_tune, schedule.batch))
                        states[idx] = model.checkpoint()
    choices = {arm: choose(values, arm, schedule) for arm in (TRUE, PRIOR)}
    choices[CONTROL] = choices[TRUE]
    chosen = {(arm, seed): states[(arm, seed, *choices[arm])] for arm in FITTED for seed in schedule.seeds}
    notes = {"schedule": {"seeds": schedule.seeds, "rates": schedule.rates, "ages": schedule.ages,
                          "rank": schedule.rank, "batch": schedule.batch, "feature_width": schedule.dimension},
             "choices": {key: {"rate": v[0], "age": v[1]} for key, v in choices.items()},
             "matched_training_exposure": exposure, "matched_initialization_verified": True,
             "null_position_bin_counts": audits, "hybrid_grid": hybrid_grid, "hybrid_dense_weight": alpha,
             "tuning_grid": [{"arm": a, "seed": s, "rate": r, "age": age, **values[a,s,r,age]}
                             for a in FITTED for s in schedule.seeds
                             for r in schedule.rates for age in schedule.ages]}
    return notes, chosen


def score(corpus, lexical, fit, checkpoints, device, schedule=SCHEDULE):
    need(corpus.supports is None and corpus.groups is None, "rank-process-has-assessment-labels")
    torch_policy()
    panel = Panel(corpus, device)
    base = score_panel(Ranker(FROZEN, 0, schedule, device), panel, schedule.batch)
    outputs = [base, lexical, hybrid(base, lexical, corpus.offsets, fit["hybrid_dense_weight"])]
    for a in FITTED:
        for s in schedule.seeds:
            outputs.append(score_panel(Ranker(a, s, schedule, device, checkpoints[a,s]), panel, schedule.batch))
    scores = np.stack(outputs).astype(np.float64, copy=False)
    ranks = np.stack([stable_ranks(x, corpus.offsets) for x in scores])
    need(scores.shape == ranks.shape == (len(arms(schedule)), len(corpus.kref)) and np.isfinite(scores).all(),
         "native-full-rank-array")
    return scores, ranks
