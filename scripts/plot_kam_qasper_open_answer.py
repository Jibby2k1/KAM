#!/usr/bin/env python3
"""Plot the matched native QASPER answer, rejection, and latency results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prepare_kam_qasper_open_answer import READERS


LABELS = ("Protected", "32-query Flash", "256-query Flash", "Full Flash")
COLORS = ("#6c7582", "#4676a0", "#63519b", "#2a7b6b")


def plot(summary, output):
    scores, timing = summary["scores"], summary["timing"]["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.5), layout="constrained")
    fig.suptitle("Open answers on 384 frozen QASPER papers", fontsize=15, fontweight="semibold")
    indices = np.arange(len(READERS))
    panels = (("supported", "answer_f1", "Supported answers", "Publisher answer F1", 100),
              ("native_unanswerable", "abstained", "Native unanswerable papers", "Exact abstention (%)", 100))
    for axis, (cohort, metric, headline, units, scale) in zip(axes[:2], panels, strict=True):
        values = [scale * scores[cohort]["mean"][reader][metric] for reader in READERS]
        bars = axis.bar(indices, values, color=COLORS, width=.66)
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        axis.set(title=headline, ylabel=units, ylim=(0, max(max(values)*1.19, 5)))

    medians = [1000 * timing[reader]["first_p50"] for reader in READERS]
    p95 = [1000 * timing[reader]["first_p95"] for reader in READERS]
    latency = axes[2]
    for i, color in enumerate(COLORS):
        latency.plot([i, i], [medians[i], p95[i]], color=color, linewidth=2)
        latency.scatter(i, p95[i], color="white", edgecolor=color, linewidth=1.5, s=35, zorder=3)
        latency.scatter(i, medians[i], color=color, s=44, zorder=3)
    latency.scatter([], [], c="#4b5563", label="p50")
    latency.scatter([], [], c="white", edgecolor="#4b5563", label="p95")
    latency.legend(loc="upper left", ncols=2, frameon=False, fontsize=9)
    latency.set(title="Batch-of-four first token", ylabel="Milliseconds", ylim=(0, 1.28*max(p95)))
    for axis in axes:
        axis.set_xticks(indices, LABELS, rotation=27, ha="right", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e3e7eb", lw=.7)
        axis.set_axisbelow(True)
    fig.supxlabel("Frozen Llama-3 8B adapters · Three seeds · HiPerGator RTX PRO 6000", fontsize=9, color="#505867")
    fig.savefig(output, dpi=185)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path)
    cli.add_argument("figure", type=Path)
    args = cli.parse_args()
    plot(json.loads(args.result.read_bytes()), args.figure)
