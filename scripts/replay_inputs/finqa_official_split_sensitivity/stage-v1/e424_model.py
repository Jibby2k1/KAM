"""Deterministic matched FinQA residual, calibration, and query-blind rankers."""

from dataclasses import dataclass
import hashlib
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from e424_io import digest, encode, need

FROZEN = "frozen_cosine"
TRUE = "true"
CONTROL = "permuted"
CALIBRATION = "type_calibrated"
PRIOR = "query_blind"
FITTED = (TRUE, CONTROL, CALIBRATION, PRIOR)


@dataclass(frozen=True)
class Schedule:
    dimension: int = 384
    rank: int = 16
    seeds: tuple = (424013, 424031, 424043, 424057, 424069)
    rates: tuple = (0.001, 0.003, 0.01)
    ages: tuple = (64, 128, 256)
    batch: int = 32


REGISTERED = Schedule()


def torch_policy():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def rng(seed, purpose, *numbers):
    wire = ":".join(map(str, ("e424", seed, purpose, *numbers))).encode("ascii")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(wire).digest(), "big"))


def update_tape(n_rows, schedule, seed):
    updates = []
    stream = rng(seed, "epoch-shuffle")
    while len(updates) < schedule.ages[-1]:
        epoch = stream.permutation(n_rows)
        updates.extend(epoch[start:start + schedule.batch]
                       for start in range(0, n_rows, schedule.batch))
    return updates[:schedule.ages[-1]]


def permute_support(corpus, seed):
    labels = []
    total = overlap = exact = forced = 0
    typed_count, typed_overlap, typed_chance = [0, 0], [0, 0], [[], []]
    for row, gold in enumerate(corpus.supports):
        lo, hi = corpus.offsets[row:row + 2]
        kind = corpus.kinds[lo:hi]
        sampled = []
        for kind_value in (0, 1):
            pool = np.flatnonzero(kind == kind_value)
            truth = {idx for idx in gold if kind[idx] == kind_value}
            n = len(truth)
            if n:
                random = rng(seed, "null-support", row, kind_value)
                draw = random.permutation(pool)[:n].tolist()
                sampled.extend(draw)
                typed_count[kind_value] += n
                typed_overlap[kind_value] += len(truth.intersection(draw))
                typed_chance[kind_value].append(n * n / len(pool))
        picked = tuple(sorted(sampled))
        need(len(picked) == len(gold), "e424-null-arity")
        total += len(gold)
        overlap += len(set(gold).intersection(picked))
        exact += picked == gold
        forced += all(sum(kind[idx] == v for idx in gold) in (0, int((kind == v).sum()))
                      for v in (0, 1))
        labels.append(picked)
    return tuple(labels), {"seed": seed, "rows": len(labels), "supports": total,
                           "overlap": overlap, "whole_set_matches": exact, "forced_rows": forced,
                           "support_by_type": typed_count, "overlap_by_type": typed_overlap,
                           "expected_overlap_by_type": [math.fsum(values) for values in typed_chance],
                           "assignment_sha256": digest(encode(labels))}


def model_arrays(arm, seed, schedule):
    if arm in (TRUE, CONTROL):
        init = rng(seed, "residual-init")
        u = (init.standard_normal((schedule.dimension, schedule.rank)) /
             math.sqrt(schedule.dimension)).astype(np.float32)
        return {"u": u, "v": np.zeros_like(u)}
    if arm == CALIBRATION:
        return {"log_scale": np.zeros((), np.float32), "table_bias": np.zeros((), np.float32)}
    if arm == PRIOR:
        return {"passage_weight": np.zeros(schedule.dimension, np.float32),
                "table_bias": np.zeros((), np.float32)}
    need(arm == FROZEN, "e424-unsupported-arm")
    return {}


class Ranker(torch.nn.Module):
    def __init__(self, arm, seed, schedule, device, arrays=None):
        super().__init__()
        self.arm = arm
        registered = model_arrays(arm, seed, schedule)
        if arrays is None:
            arrays = registered
        need(set(arrays) == set(registered), "e424-checkpoint-state-roster")
        for name, reference in registered.items():
            array = arrays[name]
            need(type(array) is np.ndarray and array.dtype == np.dtype(np.float32)
                 and array.shape == reference.shape and np.isfinite(array).all(), "e424-checkpoint-array")
            self.register_parameter(name, torch.nn.Parameter(torch.tensor(array, device=device)))

    def forward(self, query, keys, kinds):
        if self.arm == PRIOR:
            return keys @ self.passage_weight + self.table_bias * kinds
        cosine = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)
        if self.arm in (TRUE, CONTROL):
            return 20 * (cosine + ((keys @ self.v) * (query @ self.u).unsqueeze(1)).sum(-1))
        if self.arm == CALIBRATION:
            return (20 * self.log_scale.exp()) * cosine + self.table_bias * kinds
        return 20 * cosine

    def checkpoint(self):
        return {name: value.detach().cpu().numpy().copy()
                for name, value in self.named_parameters()}


class Panel:
    def __init__(self, corpus, device):
        self.corpus = corpus
        self.device = device
        self.queries = torch.as_tensor(corpus.query_vectors, device=device)
        self.keys = torch.as_tensor(corpus.key_vectors, device=device)
        self.sizes = corpus.sizes

    def coordinates(self, rows):
        lengths = self.sizes[rows]
        local = np.arange(int(lengths.max()))
        valid = local[None, :] < lengths[:, None]
        offsets = self.corpus.offsets[rows][:, None] + np.where(valid, local[None, :], 0)
        return offsets, valid

    def training_batch(self, rows, labels):
        offsets, valid = self.coordinates(rows)
        positive = np.zeros_like(valid)
        for index, row in enumerate(rows):
            positive[index, labels[row]] = True
        q, k, kinds = self.features(rows, offsets)
        return q, k, kinds, torch.as_tensor(valid, device=self.device), torch.as_tensor(
            positive, device=self.device)

    def features(self, rows, offsets):
        query = self.queries[torch.as_tensor(self.corpus.qref[rows], device=self.device)]
        keys = self.keys[torch.as_tensor(self.corpus.kref[offsets], device=self.device)]
        kinds = torch.as_tensor(self.corpus.kinds[offsets], device=self.device)
        return query, keys, kinds


def positive_nll(scores, live, positive):
    log_prob = torch.log_softmax(scores.masked_fill(~live, -torch.inf), dim=-1)
    return (-log_prob.masked_fill(~positive, 0).sum(-1) / positive.sum(-1)).mean()


@torch.no_grad()
def score_panel(model, panel, batch):
    c = panel.corpus
    if model.arm == PRIOR:
        # Equal archived passage reference plus equal type is the same bit pattern.
        passage = panel.keys @ model.passage_weight
        typed = torch.stack((passage, passage + model.table_bias), dim=0).cpu().numpy()
        result = typed[c.kinds, c.kref]
    else:
        result = np.empty(int(c.offsets[-1]), dtype=np.float32)
        for start in range(0, c.scope.questions, batch):
            rows = np.arange(start, min(start + batch, c.scope.questions))
            occurrence, valid = panel.coordinates(rows)
            scores = model(*panel.features(rows, occurrence)).cpu().numpy()
            result[occurrence[valid]] = scores[valid]
    need(result.dtype == np.dtype(np.float32) and np.isfinite(result).all(), "e424-nonfinite-rank-logits")
    return result


def stable_ranks(scores, offsets):
    rankings = np.empty(len(scores), dtype=np.int32)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        rankings[lo:hi] = np.argsort(-scores[lo:hi], kind="stable")
    return rankings


def metrics(corpus, scores):
    complete, recall, nll = [], [], []
    ranks = stable_ranks(scores, corpus.offsets)
    for i, truth in enumerate(corpus.supports):
        lo, hi = corpus.offsets[i:i + 2]
        hits = len(set(truth).intersection(ranks[lo:min(hi, lo + 3)]))
        logits = scores[lo:hi].astype(np.float64)
        peak = float(logits.max())
        nll.append(peak + math.log(float(np.exp(logits - peak).sum())) - float(logits[list(truth)].mean()))
        complete.append(hits == len(truth))
        recall.append(hits / len(truth))
    count = len(complete)
    return {"complete_at_3": sum(complete) / count, "recall_at_3": math.fsum(recall) / count,
            "positive_nll": math.fsum(nll) / count}


def arm_roster(schedule):
    return [(FROZEN, 0)] + [(arm, seed) for arm in FITTED for seed in schedule.seeds]


def ordering(metrics_at_seeds, rate, age):
    return (
        -math.fsum(value["complete_at_3"] for value in metrics_at_seeds),
        -math.fsum(value["recall_at_3"] for value in metrics_at_seeds),
        math.fsum(value["positive_nll"] for value in metrics_at_seeds),
        rate, age,
    )


def select(grid, schedule):
    choices = {}
    for arm in (TRUE, CALIBRATION, PRIOR):
        ordered = []
        for rate in schedule.rates:
            for age in schedule.ages:
                measurements = [grid[arm, seed, rate, age] for seed in schedule.seeds]
                ordered.append(ordering(measurements, rate, age))
        _, _, _, rate, age = min(ordered)
        choices[arm] = {"rate": rate, "age": age}
    choices[CONTROL] = dict(choices[TRUE])
    return choices


def fit_models(fit, tuning, schedule, device):
    need(not set(fit.groups).intersection(tuning.groups), "e424-overlapping-fit-tuning-components")
    torch_policy()
    training, evaluation = Panel(fit, device), Panel(tuning, device)
    grid, checkpoints, null_audit, exposure = {}, {}, [], []
    fixed = metrics(tuning, score_panel(Ranker(FROZEN, 0, schedule, device), evaluation, schedule.batch))
    for seed in schedule.seeds:
        shuffled, audit = permute_support(fit, seed)
        null_audit.append(audit)
        tape = update_tape(fit.scope.questions, schedule, seed)
        exposure.append({"seed": seed, "updates": len(tape),
                         "queries_exposed": sum(map(len, tape)),
                         "update_tape_sha256": digest(encode([rows.tolist() for rows in tape]))})
        for rate in schedule.rates:
            for arm in FITTED:
                labels = shuffled if arm == CONTROL else fit.supports
                model = Ranker(arm, seed, schedule, device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(.9, .98),
                                              eps=1e-8, weight_decay=.01, foreach=False, fused=False)
                for age, rows in enumerate(tape, 1):
                    q, k, kinds, live, positive = training.training_batch(rows, labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss = positive_nll(model(q, k, kinds), live, positive)
                    loss.backward()
                    optimizer.step()
                    if age in schedule.ages:
                        index = (arm, seed, rate, age)
                        checkpoints[index] = model.checkpoint()
                        grid[index] = metrics(tuning, score_panel(model, evaluation, schedule.batch))
    choices = select(grid, schedule)
    chosen = {(arm, seed): checkpoints[arm, seed, choices[arm]["rate"], choices[arm]["age"]]
              for arm, seed in arm_roster(schedule)[1:]}
    grid_rows = [{"arm": arm, "seed": seed, "rate": rate, "age": age, **grid[arm, seed, rate, age]}
                 for arm in FITTED for seed in schedule.seeds for rate in schedule.rates for age in schedule.ages]
    return {"tuning_frozen_cosine": fixed, "tuning_grid": grid_rows,
            "choices": choices, "null_support_audit": null_audit, "matched_exposure": exposure}, chosen
