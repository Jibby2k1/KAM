"""Plot the matched credit interventions on loss, retrieval, and gradients."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONTRASTS = {"original_norm": ("Original score norm", "#176c75"),
             "smaller_norm": ("Smaller score norm", "#ac6242")}
VARIANTS = {"uniform": ("Equal-share", "#aa6946"),
            "uniform_full_norm": ("Equal-share, restored norm", "#176c75"),
            "original_small_norm": ("Original direction, smaller norm", "#807098")}


def support(trace, metric):
    means = np.asarray([r[metric]["mean"] for r in trace])
    intervals = np.asarray([r[metric]["source_seed_ci"] for r in trace])
    return means, intervals


def age_in_millions(step):
    return int(step) * 1024 / 1e6


def plot(data, output):
    figure, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), layout="constrained")
    ages = data["roles"]["test"]["ages"]
    steps = sorted(ages, key=int)
    exposure = [age_in_millions(s) for s in steps]
    for axis, (metric, label, scale) in zip(axes[0], (
        ("likelihood", "Likelihood gain (nats/token)", 1),
        ("eligible_recovery", "Recovery gain (percentage points)", 100),
    ), strict=True):
        for key, (name, color) in CONTRASTS.items():
            mean, ci = support([ages[s]["crossed"][key] for s in steps], metric)
            axis.fill_between(exposure, ci[:, 0] * scale, ci[:, 1] * scale, color=color, alpha=.16)
            axis.plot(exposure, mean * scale, "o-", color=color, label=name)
        axis.axhline(0, color="#777777", linewidth=1)
        axis.set_ylabel(label)
    axes[0, 0].legend(loc="best", frameon=False)
    for variant, (name, color) in VARIANTS.items():
        trace = data["gradient_diagnostics"][variant]
        steps = sorted(trace[0], key=int)
        x = [age_in_millions(s) for s in steps]
        norms, cosines = [], []
        for step in steps:
            norms.append([])
            cosines.append([])
            for seed in trace:
                diag = seed[step]
                original, edited = diag["score_norms"]
                norms[-1].append(edited / original)
                u, v, _, uv, _, _ = diag["paths"]["query"]
                cosines[-1].append(uv / (u*v)**.5)
        for axis, values in zip(axes[1], (norms, cosines), strict=True):
            values = np.asarray(values)
            axis.plot(x, values.mean(1), "o-", color=color, label=name)
            axis.fill_between(x, values.min(1), values.max(1), color=color, alpha=.14)
    axes[1, 0].set_ylabel("Edited / original score gradient norm")
    axes[1, 1].set_ylabel("Query gradient cosine vs original")
    axes[1, 1].legend(loc="best", frameon=False, fontsize=9)
    for axis in axes.flat:
        axis.set_xlabel("Training targets (millions)")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Does spreading training credit across repeated tokens help?", fontsize=15)
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
