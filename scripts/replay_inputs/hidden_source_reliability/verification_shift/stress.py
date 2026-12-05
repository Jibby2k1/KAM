"""Audit frozen predictors under known errors in the audit channel."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from model import ARMS, make, pack
from run import digest, expected, serial
from source import CROSSED, SEEDS, TYPE_R, TYPES, draw, oracle


RATES = (0., .15, .30, .50)


def oracle_audit(panel, error):
    badge = .5 + .3 * panel["badges"]
    type_weight = np.prod(np.where(TYPES[None, :, :], badge[:, None, :], 1 - badge[:, None, :]), axis=2)
    weight = np.broadcast_to(type_weight[:, :, None] * .5, (*type_weight.shape, 2)).copy()
    acc = np.asarray(TYPE_R)[TYPES]
    h = panel["hazard"][:, None, None]
    out = []
    for s, y, a, z in zip(panel["source"].T, panel["report"].T, panel["audit"].T, panel["outcome"].T, strict=True):
        accuracy = error + (1 - 2 * error) * acc[:, a].T
        audit_proba = np.where(z[:, None] == 0, 1., np.where(z[:, None] > 0, accuracy, 1 - accuracy))
        weight *= audit_proba[:, :, None]
        correct = acc[:, s].T
        p = np.where((y[:, None] == np.arange(2)[None, :])[:, None, :], correct[:, :, None], 1 - correct[:, :, None])
        weight *= p
        weight /= weight.sum((1, 2), keepdims=True)
        weight = weight * (1 - h) + weight[..., ::-1] * h
        out.append(weight[:, :, 1].sum(1))
    return np.stack(out, 1)


def panels():
    p = draw((935309, 40673), 3072, 28, CROSSED)
    d = np.random.default_rng(403401).random(p["outcome"].shape)
    views = {str(e): {**p, "outcome": np.where(d < e, -p["outcome"], p["outcome"])} for e in RATES}
    views["none"] = {**p, "outcome": np.zeros_like(p["outcome"])}
    np.testing.assert_allclose(oracle_audit(views["0.0"], 0.), oracle(p)[0], atol=2e-14, rtol=0)
    np.testing.assert_allclose(oracle_audit(views["0.5"], .5), oracle(views["none"])[0], atol=2e-14, rtol=0)
    return views


@torch.inference_mode()
def test(root, seed, target, device):
    p = root / str(seed)
    f = p / "fit.safe.json"
    record = json.loads(f.read_bytes())
    assert record["seed"] == seed
    views = panels()
    results = {}
    for rate, d in views.items():
        known = oracle_audit(d, 0. if rate == "none" else float(rate))
        misspecified = oracle(d)[0]
        oracle_loss = expected(known, known)
        x = pack(d, device)
        arms = {}
        for arm in ARMS:
            weights = p / f"{arm}-768.pt"
            pin = record["arms"][arm]["ages"]["768"]["checkpoint_sha256"]
            assert sha256(weights.read_bytes()).hexdigest() == pin
            model = make(arm, seed, device).eval()
            saved = torch.load(weights, weights_only=True, map_location=device)
            assert saved["step"] == 768
            model.load_state_dict(saved["weights"])
            q = model(x).cpu().numpy()
            cost = (expected(known, q) - oracle_loss).mean(1)
            row = {"history_regret": cost.tolist(), "regret": float(cost.mean()),
                   "sampled_nll": float(expected(d["target"], q).mean())}
            arms[arm] = row
        results[rate] = {"oracle_misspecified_regret": float((expected(known, misspecified) - oracle_loss).mean()),
                         "oracle_sampled": float(expected(d["target"], known).mean()),
                         "oracle_expected": float(oracle_loss.mean()), "arms": arms}
    serial(target, {"seed": seed, "fit_sha256": sha256(f.read_bytes()).hexdigest(),
                    "panel_sha256": digest(views["0.0"].values()), "results": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("checkpoints", type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    test(a.checkpoints, a.seed, a.output, torch.device("cuda"))
