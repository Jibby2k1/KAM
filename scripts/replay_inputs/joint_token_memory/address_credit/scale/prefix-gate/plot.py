"""Plot the prefix-only gate against both decision-rule controls."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

BASES = (("trained", "Compared with the trained gate"), ("global", "Compared with a global weight"))
GENRES = (("gao", "GAO oversight", "#236478"), ("usgs", "USGS science", "#924e20"))
ARMS = (("positive", "Correct labels"), ("dot", "NLL-only dot"), ("sham", "Age-shifted labels"))


def draw(data, target):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.4), sharey=True, sharex=True, layout="constrained")
    for ax, (rule, title) in zip(axes, BASES, strict=True):
        ax.axvline(0, color="#808894", linewidth=1)
        ax.axvline(2, color="#808894", linewidth=1, linestyle=":")
        for i, (arm, _) in enumerate(ARMS):
            for j, (genre, name, color) in enumerate(GENRES):
                z = data["results"][genre][arm]["prefix_deltas"][rule]
                lo, hi = (x*1000 for x in z["source_seed_ci"])
                y = i + (j-.5)*.23
                ax.hlines(y, lo, hi, color=color, linewidth=1.6)
                ax.plot(z["mean"]*1000, y, "o", color=color, markersize=5, label=name if i==0 else None)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(-20, 5)
        ax.set_xlabel("Prefix gate's NLL gain (millinats/token)")
        ax.set_yticks(range(len(ARMS)), [v for _,v in ARMS])
        ax.grid(axis="x", alpha=.12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Prefix-only memory gating on held report text", fontsize=14,
                 fontweight="bold")
    fig.savefig(target, dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("figure", type=Path)
    a = p.parse_args()
    draw(json.loads(a.summary.read_text()), a.figure)
