#!/usr/bin/env python3
"""Plot the fixed-width rotary placement curve and causal edge controls."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


CASES = (
    ("K1", "Learned bank", "#0d766d", "o"),
    ("T1", "Widened decoder", "#26479d", "s"),
)


def plot(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "kam-rotary-placement", "text.color": "#1a2742",
                         "axes.labelcolor": "#1a2742", "xtick.color": "#44526a",
                         "ytick.color": "#44526a"})
    fig, (curve, mask) = plt.subplots(1, 2, figsize=(10.8, 4.9), gridspec_kw={"width_ratios": [1.3, 1.]})
    fig.subplots_adjust(left=.085, right=.982, top=.78, bottom=.27, wspace=.32)
    fig.text(.085, .92, "Evidence placement in 160-token prompts", fontsize=17, weight="bold")
    fig.text(.085, .86, "The same ordered associations and filler are moved to each position.",
             fontsize=10.5, color="#44526a")
    for number, (arm, label, color, marker) in enumerate(CASES):
        placements = summary["curves"][arm]
        positions = sorted(placements, key=int, reverse=True)
        distance = [np.mean(placements[start]["delay_range"]) for start in positions]
        values = np.asarray([placements[start]["by_seed"]["joint"] for start in positions])
        curve.plot(distance, values.mean(axis=1), color=color, marker=marker,
                   linewidth=2.1, markersize=4, label=label, zorder=3)
        curve.fill_between(distance, values.min(axis=1), values.max(axis=1),
                           color=color, alpha=.09, linewidth=0)
        results = [summary["target_minus_decoy"][arm][start]["L2-mask"]["joint"]
                   for start in ("133","67","3")]
        points = np.array([r["delta"] for r in results])
        bounds = np.array([r["paired_seed_and_episode_interval"] for r in results]).T
        mask.errorbar(np.arange(len(results))+(-.1 if number == 0 else .1), points,
                      yerr=np.maximum(0., np.stack((points-bounds[0], bounds[1]-points))),
                      color=color, marker=marker, capsize=3, lw=1.5, ls="none")
    curve.set(title="Both mirrored answers correct", xlabel="Answer-to-query distance in tokens",
              ylabel="Exact paired recall", ylim=(0,1.04))
    curve.yaxis.set_major_formatter(PercentFormatter(1.))
    mask.axhline(0, color="#61718a", linewidth=1)
    mask.set(title="Masking the evidence at layer 2", xlabel="Answer-to-query distance", ylabel="Target mask − decoy mask",
             xticks=(0,1,2), xticklabels=("Near\n3–25", "Middle\n69–91", "Far\n133–155"))
    mask.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    for ax in (curve,mask):
        ax.title.set_ha("left")
        ax.title.set_position((0.,1.02))
        ax.title.set_weight("bold")
        ax.title.set_fontsize(12)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c4d0")
        ax.grid(axis="y", color="#dce3ea", linewidth=.75)
        ax.tick_params(length=0, pad=5)
    handles, labels = curve.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower left",bbox_to_anchor=(.075,.101),ncol=2,frameon=False)
    fig.text(.085,.072,"Left: means and ranges across five paired seeds. Distances use the midpoint of each placement band.",
             fontsize=8.7,color="#44526a")
    fig.text(.085,.039,"Right: paired 95% intervals resample both fit seeds and shared episodes.",fontsize=8.7,color="#44526a")
    fig.savefig(output, dpi=175, facecolor="white", metadata={"Date": None} if output.suffix.lower() == ".svg" else None)
    if output.suffix.lower() == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines())+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
