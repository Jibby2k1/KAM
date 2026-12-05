"""Frozen signed-term and calibration diagnosis on the original GDP study."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from learn import inputs, initialize, SEEDS
from reference import card, group_weights, interval, load, logloss, sigmoid

ARMS = ("gru_audit", "gru_blind", "signed_audit", "signed_blind")
CAPS = (.25, .5, 1., 2.)
SCALE = (.125, .25, .5, .75, 1.)


@torch.inference_mode()
def replay(root, models, role):
    result = {}
    columns = {"label": [], "date": [], "size": []}
    device = torch.device("cpu")
    for fold in range(4):
        batch = load(root, role, fold)
        columns["label"].append(batch["labels"][:, 0])
        columns["date"].append(batch["q"])
        columns["size"].append(4 * np.abs(batch["signed"]).max(1))
        x = inputs(batch, device)
        for seed in SEEDS:
            location = models / f"{fold}-{seed}"
            ledger = json.loads((location / "fit.json").read_bytes())
            for arm in ARMS:
                reader = initialize(arm, seed, device).eval()
                path = location / f"{arm}-256.pt"
                assert sha256(path.read_bytes()).hexdigest() == ledger["arms"][arm]["ages"]["256"]
                reader.load_state_dict(torch.load(path, weights_only=True)["model"])
                base, coefficient, support = reader.parts(*x)
                live = reader.combine(base, coefficient, support).numpy()
                erased = reader.combine(base, torch.zeros_like(coefficient), support).numpy()
                if role == "test":
                    with np.load(location / "held.npz", allow_pickle=False) as saved:
                        np.testing.assert_array_equal(live, saved[f"{arm}:256"])
                        if arm.endswith("audit"):
                            np.testing.assert_array_equal(erased, saved[f"{arm}:erase_coefficient"])
                variants = {"full": live, "erased": erased}
                for scale in SCALE:
                    variants[f"scale_{scale}"] = scale * live
                if arm.startswith("signed"):
                    for cap in CAPS:
                        variants[f"cap_{cap}"] = reader.combine(base, coefficient, support.clamp(-cap, cap)).numpy()
                for k, scores in variants.items():
                    result.setdefault(arm, {}).setdefault(k, {}).setdefault(seed, []).append(scores)
    outputs = {arm: {k: np.stack([np.concatenate(v[s]) for s in SEEDS])
                     for k, v in variants.items()} for arm, variants in result.items()}
    return outputs, {k: np.concatenate(v) for k, v in columns.items()}


def metrics(z, y, date):
    rows = [card(p, y, date) for p in z]
    probs = sigmoid(z)
    incorrect = ((z > 0) != (y > .5)) & (y != .5) & (z != 0)
    weights = group_weights(date) * incorrect.mean(0)
    confidence = (np.maximum(probs, 1 - probs) * incorrect).mean(0) @ group_weights(date)
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]} | {
        "incorrect_confidence": float(confidence / weights.sum()) if weights.any() else None}


def diagnose(root, models):
    dev, d = replay(root, models, "dev")
    held, t = replay(root, models, "test")
    selected = {}
    dev_nll = {}
    for arm, variants in dev.items():
        scores = {k: metrics(z, d["label"], d["date"])["nll"] for k, z in variants.items()}
        dev_nll[arm] = scores
        selected[arm] = {}
        for method in ("scale", "cap"):
            candidates = [k for k in scores if k.startswith(method)]
            if candidates:
                selected[arm][method] = min(candidates, key=scores.get)
    date, y, size = (t[k] for k in ("date", "label", "size"))
    covid = np.isin(date, [8081, 8082])
    slices = {"all": np.ones(len(y), bool), "2020q2_q3": covid, "other_quarters": ~covid,
              "under_half_point": size < .5, "half_to_two_points": (size >= .5) & (size < 2),
              "at_least_two_points": size >= 2}
    output = {}
    for name, mask in slices.items():
        q, labels = date[mask], y[mask]
        record = {"rows": int(mask.sum()), "quarters": len(set(q)), "metrics": {}, "intervals": {}}
        for arm, variants in held.items():
            results = {}
            for k, z in variants.items():
                results[k] = metrics(z[:, mask], labels, q)
            record["metrics"][arm] = results
            if name == "all":
                base = variants["full"][:, mask]
                for k in ("erased", *selected[arm].values()):
                    delta = logloss(base, labels) - logloss(variants[k][:, mask], labels)
                    record["intervals"][f"{arm}_{k}"] = interval(delta.mean(0), q)
        output[name] = record
    return {"development_nll": dev_nll, "selected": selected, "held": output}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("tapes", "models", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = diagnose(a.tapes, a.models)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
