"""Plot how much target-aware headroom each stage adds."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {"dot": "Dot", "positive": "Correct labels", "sham": "Shifted labels",
        "wider_lexical": "Wider lexical"}
STAGES = ("correct_values_in_list", "remaining_addresses", "gate_endpoint")
LABELS = ("Perfect vote within list", "All causal addresses", "Target-aware gate")
COLORS = ("#186d76", "#d27c32", "#7165a4")


def plot(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10.5, 5.8))
    for i, (role, role_label) in enumerate((("book", "Books"), ("fr", "Federal Register"))):
        for j, (stratum, subset) in enumerate((("all", "all targets"),
                                               ("lexical_miss", "lexical misses"))):
            ax = axes[i, j]
            for k, (stage, color) in enumerate(zip(STAGES, COLORS, strict=True)):
                gains = [summary["arms"][arm][role][stratum]["gains"][stage] for arm in ARMS]
                means = np.array([gain["mean"] for gain in gains])
                ci = np.array([gain["source_seed_ci"] for gain in gains])
                y = np.arange(len(ARMS)) + .21 * (k - 1)
                ax.hlines(y, ci[:, 0], ci[:, 1], color=color, lw=2, alpha=.73)
                ax.scatter(means, y, color=color, s=23, zorder=3, label=LABELS[k])
            ax.set_yticks(range(len(ARMS)), list(ARMS.values()))
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{role_label} · {subset}", loc="left", weight="semibold")
            ax.grid(axis="x", alpha=.20)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("Additional possible NLL reduction (nats per target)")
    axes[0, 0].invert_yaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.55, .025), ncol=3, frameon=False)
    fig.suptitle("Where the frozen memory reader leaves probability on the table",
                 x=.50, y=.98, weight="semibold", fontsize=15)
    fig.text(.50, .916, "Each intervention sees the true next token. Bars show paired source-and-seed intervals.",
             ha="center", color="#535b63")
    fig.subplots_adjust(left=.15, right=.975, top=.84, bottom=.16, hspace=.48, wspace=.18)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
