"""Validate fit/held receipts and summarize paired quarter-level results."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from data import tape_digest
from learn import AGES, ARMS, BATCH, SEEDS
from reference import card, group_weights, interval, load, logloss, sigmoid


def summarize(tapes, models):
    test = [load(tapes, "test", fold) for fold in range(4)]
    receipts = []
    scored = {}
    for seed in SEEDS:
        collected = {}
        for fold in range(4):
            root = models / f"{fold}-{seed}"
            fit_bytes = (root / "fit.json").read_bytes()
            fit = json.loads(fit_bytes)
            held = json.loads((root / "held.json").read_bytes())
            assert (fit["seed"], fit["fold"], fit["targets"]) == (seed, fold, AGES[-1] * BATCH)
            assert sha256(fit_bytes).hexdigest() == held["fit_sha256"]
            assert tape_digest(load(tapes, "train", fold)) == fit["tape_sha256"]
            assert tape_digest(test[fold]) == held["tape_sha256"]
            assert len({a["initial_sha256"] for a in fit["arms"].values()}) == 1
            assert len({a["parameters"] for a in fit["arms"].values()}) == 1
            with np.load(root / "held.npz", allow_pickle=False) as w:
                for key in w.files:
                    collected.setdefault(key, []).append(w[key])
            receipts.append({"fit": fit, "held": held})
        scored[seed] = {k: np.concatenate(v) for k, v in collected.items()}

    target = np.concatenate([v["labels"] for v in test])
    q = np.concatenate([v["q"] for v in test])
    source = np.concatenate([v["sources"] for v in test])
    h = np.concatenate([v["history"] for v in test])
    matched = scored[SEEDS[0]]["matched"]
    assert all(np.array_equal(matched, s["matched"]) for s in scored.values())
    y = target[:, 0]
    first = np.isfinite(target[:, 1])

    def term(key):
        return np.stack([s[key] for s in scored.values()])

    def losses(key):
        return logloss(term(key), y)

    def aggregate(key, date, labels, mask):
        z = term(key)[:, mask]
        stat = [card(v, labels[mask], date[mask]) for v in z]
        return {k: mean(s[k] for s in stat) for k in stat[0]}

    def change(first_key, second_key, eligible=None):
        take = np.ones(len(q), bool) if eligible is None else eligible
        values = (losses(first_key) - losses(second_key))[:, take]
        by_seed = (values @ group_weights(q[take])).tolist()
        result = interval(values.mean(0), q[take])
        error = 2.7764451052 * stdev(by_seed) / len(by_seed) ** .5
        return dict(result, seed_scores=by_seed,
                    seed_95_fixed_targets=[mean(by_seed) - error, mean(by_seed) + error])

    curves = {arm: {age: aggregate(f"{arm}:{age}", q, y, np.ones(len(q), bool)) for age in AGES} for arm in ARMS}
    endpoint = AGES[-1]
    raw = {}
    for arm in ("gru_audit", "signed_audit"):
        base = f"{arm}:{endpoint}"
        raw[arm] = {
            "gain_over_blind": change(f"{arm.replace('audit', 'blind')}:{endpoint}", base),
            "matched_swap_cost": change(f"{arm}:history_swap", base, matched),
            "all_swap_cost": change(f"{arm}:all_swap", base),
            "first_release_secondary": aggregate(base, q, target[:, 1], first),
        }
        for key in ("history_swap", "insert_coefficient", "undo_coefficient", "erase_coefficient"):
            v = (sigmoid(term(f"{arm}:{key}")) - sigmoid(term(base)))[:, matched]
            raw[arm][key + "_mean_abs_probability_move"] = float(np.abs(v).mean(0) @ group_weights(q[matched]))
        raw[arm]["history_effect_after_coefficient_undo"] = float(
            np.abs(sigmoid(term(f"{arm}:undo_coefficient")) - sigmoid(term(base)))[:, matched].mean(0)
            @ group_weights(q[matched]))
        raw[arm]["erase_cost"] = change(f"{arm}:erase_coefficient", base)

    both = (h[..., 0].sum(2) > 0).all(1)
    mean_abs_error = (h[..., 3].sum(2) / np.maximum(h[..., 0].sum(2), 1.)) * 4.
    advantage = mean_abs_error[:, 1] - mean_abs_error[:, 0]
    reliability_curve = {}
    bins = [-np.inf, -1.0, -.5, -.2, 0.0, .2, .5, 1.0, np.inf]
    for i, (a, b) in enumerate(zip(bins[:-1], bins[1:], strict=True)):
        select = both & matched & (advantage >= a) & (advantage < b)
        if not select.any():
            continue
        w = group_weights(q[select])
        keys = ("gru_audit", "signed_audit")
        matched_response = {}
        for arm in keys:
            v = (sigmoid(term(f"{arm}:{endpoint}")) - sigmoid(term(f"{arm}:history_swap")))[:, select]
            matched_response[arm] = float(v.mean(0) @ w)
        reliability_curve[str(i)] = {"advantage": float(advantage[select] @ w), "count": int(select.sum()),
                                     "quarters": len(set(q[select])), "signed": matched_response["signed_audit"],
                                     "gru": matched_response["gru_audit"]}
    outcome = {"held_rows": len(q), "held_quarters": len(set(q)), "held_ids": len(set(source.ravel())),
               "match_eligible": int(matched.sum()), "match_quarters": len(set(q[matched])),
               "parameters": receipts[0]["fit"]["arms"][ARMS[0]]["parameters"], "curves": curves,
               "diagnostics": raw, "reliability_response": reliability_curve,
               "signed_gain_full": change(f"gru_audit:{endpoint}", f"signed_audit:{endpoint}"),
               "signed_gain_blind": change(f"gru_blind:{endpoint}", f"signed_blind:{endpoint}")}
    return outcome, receipts


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("tapes", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("receipts", type=Path)
    a = p.parse_args()
    summary, receipts = summarize(a.tapes, a.models)
    a.result.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    a.receipts.write_text(json.dumps(receipts, sort_keys=True, allow_nan=False) + "\n")
