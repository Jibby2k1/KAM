"""Matched direct template coefficients with immutable full-pool scoring."""

from hashlib import sha256
from math import fsum
from time import perf_counter

import numpy as np

from contract_ranker_e430 import row_metrics
from e424_io import digest, encode, need, pin
from e424_model import Panel, positive_nll, stable_ranks, torch, torch_policy, update_tape
from e426_model import cosine_logits

LAMBDAS = (.001, .01, .1)
TEMPERATURE_EXPONENTS = (-2, -1, 0, 1, 2)
FIT_QUERY_CAP_PER_TEMPLATE = 8
MAX_TEMPLATES = 17


def template_indices(panel, local_keys, table):
    need(len(local_keys) == panel.query_vectors.shape[0] and len(set(local_keys)) == len(local_keys)
         and all(pin(key) for key in local_keys), "e433-full-template-key-roster")
    lookup = {key: i for i, key in enumerate(table)}
    remap = np.asarray([lookup.get(key, -1) for key in local_keys], dtype=np.int64)
    return remap[panel.qref]


class Head(torch.nn.Module):
    def __init__(self, dimensions, templates, device, value=None):
        super().__init__()
        expected = (templates, dimensions)
        if value is None:
            values = torch.zeros(expected, dtype=torch.float32, device=device)
        else:
            need(value.shape == expected and value.dtype == np.dtype(np.float32)
                 and np.isfinite(value).all(), "e433-template-coefficient-schema")
            values = torch.tensor(value, device=device)
        self.beta = torch.nn.Parameter(values)

    def forward(self, q, k, refs):
        original = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1)
        learned = torch.bmm(k, self.beta[refs].unsqueeze(-1)).squeeze(-1)
        return 20. * (original + learned)

    def archive(self):
        v = self.beta.detach().cpu().numpy().copy()
        need(np.isfinite(v).all(), "e433-finite-trained-head")
        return v


@torch.no_grad()
def score(head, panel, ids, batch):
    c = panel.corpus
    result = np.empty(len(c.kref), np.float64)
    fallback = cosine_logits(c) if (ids < 0).any() else None
    for start in range(0, c.scope.questions, batch):
        rows = np.arange(start, min(start + batch, c.scope.questions))
        coordinates, live = panel.coordinates(rows)
        q, k, _ = panel.features(rows, coordinates)
        refs = torch.as_tensor(np.maximum(ids[rows], 0), device=panel.device)
        predicted = head(q, k, refs).cpu().numpy()
        known = ids[rows] >= 0
        write = live & known[:, None]
        result[coordinates[write]] = predicted[write]
        if fallback is not None:
            unknown = live & ~known[:, None]
            occurrence = coordinates[unknown]
            result[occurrence] = fallback[occurrence]
    need(np.isfinite(result).all(), "e433-native-finite-score")
    return result


def nll(scores, support):
    peak = float(max(scores))
    return peak + float(np.log(np.exp(scores - peak).sum())) - float(scores[list(support)].mean())


def temperature_audit(corpus, ids, values, fit_nll):
    scores_of_group = {}
    frozen_status = {}
    orders = stable_ranks(values, corpus.offsets)
    for i, (left, right) in enumerate(zip(corpus.offsets[:-1], corpus.offsets[1:], strict=True)):
        original = values[left:right]
        evidence = corpus.supports[i] if fit_nll else None
        row_losses = []
        for exponent in TEMPERATURE_EXPONENTS:
            calibrated = np.ldexp(original, -exponent)
            restored = np.ldexp(calibrated, exponent)
            need(np.isfinite(calibrated).all() and np.array_equal(restored.view(np.uint64), original.view(np.uint64))
                 and np.array_equal(np.argsort(-calibrated, kind="stable"), orders[left:right]),
                 "e433-exact-template-temperature-order")
            if fit_nll:
                row_losses.append(nll(calibrated, evidence))
        if fit_nll:
            group_index = int(corpus.qref[i])
            known = int(ids[i]) >= 0
            need(frozen_status.setdefault(group_index, known) == known, "e433-consistent-template-temperature-role")
            scores_of_group.setdefault(group_index, []).append(row_losses)
    audit = {"templates_present": int(len(np.unique(corpus.qref))), "checked_rows": len(ids),
             "numeric_powers_tested": list(TEMPERATURE_EXPONENTS),
             "exact_rank_and_roundtrip": True, "fallback_query_rows": int((ids < 0).sum()),
             "calibration_changed_stored_scores": False}
    if fit_nll:
        bins = {str(k): 0 for k in TEMPERATURE_EXPONENTS}
        after, before = [], []
        unit = TEMPERATURE_EXPONENTS.index(0)
        for template, vals in scores_of_group.items():
            group = list(zip(*vals, strict=True))
            chosen = unit if not frozen_status[template] else min(range(len(group)),
                                                   key=lambda idx: (fsum(group[idx]), abs(idx - unit), idx))
            bins[str(TEMPERATURE_EXPONENTS[chosen])] += 1
            before.extend(group[unit])
            after.extend(group[chosen])
        audit.update(template_temperature_histogram=bins, mean_unit_nll=fsum(before) / len(ids),
                     mean_in_tuning_template_calibrated_nll=fsum(after) / len(ids))
    return audit


def overlap_feature_audit(fit, fkeys, tune, tkeys):
    new = {key: tune.query_vectors[idx].astype(np.float64) for idx, key in enumerate(tkeys)}
    deltas = [fit.query_vectors[idx].astype(np.float64) - new[key]
              for idx, key in enumerate(fkeys) if key in new]
    need(bool(deltas), "e433-no-same-template-feature-audit")
    l2 = [float(np.linalg.norm(d)) for d in deltas]
    return {"shared_token_keys": len(l2), "tuning_only_token_keys": len(set(tkeys) - set(fkeys)),
            "exact_same_vector_count": sum(x == 0 for x in l2), "max_l2_displacement": max(l2),
            "mean_l2_displacement": fsum(l2) / len(l2)}


def diagnostic_rows(corpus, ids):
    strata = {}
    for i, t in enumerate(ids):
        strata.setdefault(int(t), []).append(i)
    choose = []
    for pool in strata.values():
        ordered = sorted(pool, key=lambda i: sha256(encode(["e433-fit-gradient-subset-v1", i])).digest())
        choose.extend(ordered[:FIT_QUERY_CAP_PER_TEMPLATE])
    return sorted(choose)


def independent_gradient(corpus, ids, beta, selected, strength):
    weights = beta.astype(np.float64)
    n = len(selected)
    grad = (strength / len(weights)) * weights
    losses = []
    candidate_rows = 0
    for ordinal in selected:
        a, b = corpus.offsets[ordinal:ordinal + 2]
        t = ids[ordinal]
        q = corpus.query_vectors[corpus.qref[ordinal]].astype(np.float64)
        keys = corpus.key_vectors[corpus.kref[a:b]].astype(np.float64)
        logits = 20. * np.einsum("ij,j->i", keys, q + weights[t], optimize=False)
        target = corpus.supports[ordinal]
        losses.append(nll(logits, target))
        dist = np.exp(logits - logits.max())
        dist /= dist.sum()
        dist[list(target)] -= 1. / len(target)
        grad[t] += (20. / n) * np.einsum("i,ij->j", dist, keys, optimize=False)
        candidate_rows += b - a
    objective = (fsum(losses) / n) + .5 * strength * float(np.square(weights).sum()) / len(weights)
    norm = float(np.linalg.norm(grad))
    envelope = float(np.linalg.norm(grad, axis=1).max())
    need(np.isfinite(norm) and np.isfinite(objective) and np.isfinite(envelope), "e433-finite-independent-gradient")
    return {"queries": n, "candidate_occurrences": int(candidate_rows),
            "subset_ordinals_sha256": digest(encode(selected)), "objective_nats_plus_ridge": objective,
            "coefficient_gradient_frobenius": norm, "max_template_gradient_l2": envelope}


def compare_selection(grid, seeds):
    choices = []
    for ridge in LAMBDAS:
        records = [grid[ridge, seed] for seed in seeds]
        order = (-fsum(r["map"] for r in records), -fsum(r["complete5"] for r in records),
                 fsum(r["positive_nll"] for r in records), -ridge)
        choices.append((order, ridge))
    return min(choices)[1]


def check_tape(role, cfg, seed, archived, age):
    tape = update_tape(role.scope.questions, cfg, seed)
    key = digest(encode([r.tolist() for r in tape]))
    need(archived == {"seed": seed, "updates": len(tape), "queries_exposed": sum(map(len, tape)),
                      "update_tape_sha256": key}, "e433-unchanged-e430-exposure-tape")
    selected = tape[:age]
    return tape, {"seed": seed, "parent_full_tape_sha256": key, "updates_executed_per_trial": len(tape),
                  "query_exposures_executed_per_trial": sum(map(len, tape)), "selected_updates": len(selected),
                  "selected_query_exposures": sum(map(len, selected)),
                  "selected_tape_sha256": digest(encode([r.tolist() for r in selected]))}


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def fit_once(f, t, tables, fit_ind, tune_ind, time_order, age, rate, ridge, device, cfg):
    need(age in cfg.ages and age <= len(time_order), "e433-parent-selected-age")
    head = Head(cfg.dimension, len(tables), device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=rate, betas=(.9, .98),
                                  eps=1e-8, weight_decay=.01, foreach=False, fused=False)
    synchronize(device)
    began = perf_counter()
    for step, indices in enumerate(time_order, 1):
        q, k, _, live, positive = f.training_batch(indices, f.corpus.supports)
        template = torch.as_tensor(fit_ind[indices], device=device)
        optimizer.zero_grad(set_to_none=True)
        nll_loss = positive_nll(head(q, k, template), live, positive)
        penalty = (.5 * ridge) * (head.beta.square().sum(dim=1).mean())
        (nll_loss + penalty).backward()
        optimizer.step()
        if step == age:
            synchronize(device)
            selected_wall = perf_counter() - began
            checkpoint = head.archive()
    synchronize(device)
    fit_wall = perf_counter() - began
    selection_head = Head(cfg.dimension, len(tables), device, value=checkpoint)
    logits = score(selection_head, t, tune_ind, cfg.batch)
    return checkpoint, row_metrics(t.corpus, logits), {"selected_fit_wall_s": selected_wall,
                                                       "full_fit_wall_s": fit_wall}


def fit_direct(fit, tuning, parent, cfg, device, *, template_count=MAX_TEMPLATES):
    fc, fkeys, _ = fit
    tc, tkeys, _ = tuning
    need(fc.scope.role == "fit" and tc.scope.role == "tuning" and fc.groups is not None and tc.groups is not None
         and set(fc.groups).isdisjoint(tc.groups) and len(fkeys) == len(set(fkeys)) == template_count,
         "e433-fit-template-role-or-component")
    keys = tuple(sorted(fkeys))
    fids, tids = template_indices(fc, fkeys, keys), template_indices(tc, tkeys, keys)
    need((fids >= 0).all() and len(set(fids.tolist())) == template_count, "e433-fit-all-template-rows")
    rate, age = (parent["choices"]["true"][name] for name in ("rate", "age"))
    need(rate in cfg.rates and age in cfg.ages, "e433-parent-selected-settings")
    torch_policy()
    f, t = Panel(fc, device), Panel(tc, device)
    grid, states, timing, counts = {}, {}, {}, []
    for seed, archived in zip(cfg.seeds, parent["matched_exposure"], strict=True):
        tape, exposure = check_tape(fc, cfg, seed, archived, age)
        counts.append(exposure)
        for ridge in LAMBDAS:
            values, measured, clock = fit_once(f, t, keys, fids, tids, tape, age, rate, ridge, device, cfg)
            states[ridge, seed], grid[ridge, seed], timing[ridge, seed] = values, measured, clock
    chosen = compare_selection(grid, cfg.seeds)
    out = {seed: states[chosen, seed] for seed in cfg.seeds}
    check_rows = diagnostic_rows(fc, fids)
    grad, calibration = [], []
    for seed in cfg.seeds:
        tested = Head(cfg.dimension, len(keys), device, out[seed])
        tune_scores = score(tested, t, tids, cfg.batch)
        grad.append({"seed": seed, **independent_gradient(fc, fids, out[seed], check_rows, chosen)})
        calibration.append({"seed": seed, **temperature_audit(tc, tids, tune_scores, True)})
    return {"selected_ridge": chosen, "rate": rate, "age": age, "templates": len(keys),
            "dimension": cfg.dimension, "trained_scalars": len(keys) * cfg.dimension,
            "template_set_sha256": digest(encode(keys)), "matched_exposure": counts,
            "tuning_grid": [{"ridge": ridge, "seed": seed, **grid[ridge, seed], **timing[ridge, seed]}
                            for ridge in LAMBDAS for seed in cfg.seeds],
            "fit_tune_feature_displacement": overlap_feature_audit(fc, fkeys, tc, tkeys),
            "selected_bounded_independent_gradient": grad,
            "tuning_template_temperature_diagnostic": calibration}, keys, out
