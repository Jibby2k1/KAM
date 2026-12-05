"""Test information beyond token and position in the frozen pilot states."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from run import ARMS, BATCH, SEEDS, SETTINGS, STEPS, V, WIDTH, make, measure, models, panel

CALIBRATION = 733701
TEST = 733702
N = 128
RIDGE = 0.001
SEED = 733703
CUTS = {"first_4": (0, 4), "next_4": (4, 8), "rest": (8, 24), "whole_suffix": (0, 24)}


def design(episode):
    return np.arange(WIDTH)[None, :] * V + episode.symbols[:, :-1]


def group_mean(group, values):
    n = WIDTH * V
    counts = np.bincount(group, minlength=n)
    if not np.all(counts > 0):
        raise ValueError("A calibration token-by-position group is missing")
    summed = np.zeros((n, *values.shape[1:]))
    np.add.at(summed, group, values)
    return summed / counts.reshape(n, *((1,) * (values.ndim - 1)))


def probe(calib, test, h_cal, h_test):
    g0, g1 = design(calib[0]).ravel(), design(test[0]).ravel()
    y0, y1 = calib[2].ravel(), test[2].ravel()
    x0 = h_cal.reshape(len(g0), -1).astype(float)
    x1 = h_test.reshape(len(g1), -1).astype(float)
    token_baseline = group_mean(g0, y0)
    calibration_hidden_mean = group_mean(g0, x0)
    x0 -= calibration_hidden_mean[g0]
    x1 -= calibration_hidden_mean[g1]
    scale = np.sqrt(np.square(x0).mean(axis=0)).clip(1e-8)
    x0 /= scale
    x1 /= scale
    w = np.linalg.solve(x0.T @ x0 + RIDGE * len(x0) * np.eye(x0.shape[1]),
                        x0.T @ (y0 - token_baseline[g0]))
    target = y1.reshape(N, WIDTH)
    base = token_baseline[g1].reshape(N, WIDTH)
    model = (x1 @ w + token_baseline[g1]).clip(0, 1).reshape(N, WIDTH)
    return np.square(base - target).mean(1), np.square(model - target).mean(1)


def summarize(values, draws):
    pooled = values.mean(0)
    return {"mean": float(pooled.mean()), "by_fit": values.mean(1).tolist(),
            "ci95": np.quantile(pooled[draws].mean(1), [.025, .975]).tolist()}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    calib, test = (panel(seed, "held", N) for seed in (CALIBRATION, TEST))
    seen = set()
    archived = json.loads((args.checkpoints.parent / "results.json").read_text())
    for seed in SEEDS:
        identifiers = [h for i in range(STEPS) for h in
                       make(seed * 1000 + i, BATCH, *SETTINGS["held"]).identities()]
        assert sha256("".join(identifiers).encode()).hexdigest() == archived["fit"][str(seed)]["data"]
        assert not seen.intersection(identifiers) and len(identifiers) == len(set(identifiers))
        seen.update(identifiers)
    orig = (panel(732900, "held", 96), panel(732901, "shift", 96), panel(732990, "held", 32))
    for item in (*orig, calib, test):
        identifiers = item[0].identities()
        assert not seen.intersection(identifiers) and len(identifiers) == len(set(identifiers))
        seen.update(identifiers)
    draws = np.random.default_rng(SEED).integers(N, size=(10_000, N))
    by_model = {a: [] for a in ARMS}
    ablations = {band: [] for band in CUTS}
    baseline_errors = []
    for seed in SEEDS:
        for arm, m in models(seed).items():
            m.load_state_dict(torch.load(args.checkpoints / f"{seed}-{arm}-{STEPS}.pt", weights_only=True, map_location="cpu"))
            _, h_cal = measure(m, calib)
            test_values, h_test = measure(m, test)
            base, predicted = probe(calib, test, h_cal, h_test)
            by_model[arm].append(base - predicted)
            baseline_errors.append(base)
            if arm == "gru":
                changed, _ = measure(m, test, reset=WIDTH//2)
                extra = changed["expected"] - test_values["expected"]
                for band, (lo, hi) in CUTS.items():
                    ablations[band].append(extra[:, WIDTH//2+lo:WIDTH//2+hi].mean(1))
    assert all(np.array_equal(x, baseline_errors[0]) for x in baseline_errors)
    data = {"study": "kam-recurrent-pretraining-frozen-state-probe-v1", "calibration": CALIBRATION, "test": TEST,
            "episodes_per_role": N, "authenticated_unique_matrix_pairs": len(seen),
            "position_symbol_baseline_mse": float(baseline_errors[0].mean()),
            "probe_gain_mse": {a: summarize(np.stack(v), draws) for a,v in by_model.items()},
            "reset_expected_nll_cost": {b: summarize(np.stack(v), draws) for b,v in ablations.items()}}
    args.output.write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
