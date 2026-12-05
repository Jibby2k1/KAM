"""Measure pre-report coupling that a shared signed likelihood weight omits."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from source import TYPES, cohort, masks, oracle


def summarize(panel, levels):
    expected, _ = oracle(panel, levels)
    priors = .5 + .3 * panel["badges"]
    prior = np.prod(np.where(TYPES[None, :, :], priors[:, None, :], 1 - priors[:, None, :]), axis=2)
    weight = np.broadcast_to(prior[:, :, None] * .5, (*prior.shape, 2)).copy()
    h = panel["hazard"]
    acc = np.asarray(levels)[TYPES]
    corrections, audit_shift, reconstructed = [], [], []
    for t, (s, y, source, outcome) in enumerate(zip(panel["source"].T, panel["report"].T,
                                                  panel["audit"].T, panel["outcome"].T, strict=True)):
        before = weight[:, :, 1].sum(1)
        a = acc[:, source].T
        likelihood = np.where(outcome[:, None] == 0, 1.,
                              np.where(outcome[:, None] > 0, a, 1 - a))
        weight *= likelihood[:, :, None]
        weight /= weight.sum((1, 2), keepdims=True)
        b = weight[:, :, 1].sum(1)
        audit_shift.append(np.abs(b - before))
        # a0 and a1 are the current source's conditional accuracy under each possible fact.
        r = acc[:, s].T
        conditional = (weight * r[:, :, None]).sum(1) / weight.sum(1)
        z0, z1 = conditional.T
        lp = np.log(z1 / (1 - z0))
        lm = np.log((1 - z1) / z0)
        corrections.append(np.abs(.5 * (lp + lm)))
        logits = np.log(b / (1 - b)) + np.where(y, lp, lm)
        reconstructed.append(h + (1 - 2 * h) / (1 + np.exp(-logits)))
        weight *= np.where((y[:, None] == np.arange(2)[None, :])[:, None, :],
                           r[:, :, None], (1 - r)[:, :, None])
        weight /= weight.sum((1, 2), keepdims=True)
        weight = ((1 - h[:, None, None]) * weight + h[:, None, None] * weight[..., ::-1])
    np.testing.assert_allclose(np.stack(reconstructed, 1), expected, atol=2e-14, rtol=0)
    values = {"omitted_log_odds_intercept": np.stack(corrections, 1),
              "audit_only_prior_shift": np.stack(audit_shift, 1)}
    summary = {}
    for part, selected in masks(panel, levels).items():
        record = {}
        for k, v in values.items():
            x = v[selected]
            record[k] = {"mean_absolute": float(x.mean()), "p95_absolute": float(np.quantile(x, .95)),
                         "fraction_above_point01": float((x > .01).mean())}
        summary[part] = record
    return summary


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    s = {r: summarize(*cohort(r)) for r in ("seen", "crossed", "shifted")}
    a.output.write_text(json.dumps(s, sort_keys=True, allow_nan=False) + "\n")
