"""Render matched learning trajectories at both decoder widths."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONTROLS = {
    "dot": ("NLL-only dot", "#155b82"),
    "sham": ("Age-shifted labels", "#a64e1d"),
    "wider_lexical": ("Wider lexical memory", "#247a58"),
}
PANELS = [
    ("likelihood", "Held NLL reduction\n(nats per token)", 1),
    ("eligible_recovery", "Extra eligible recovery\n(percentage points)", 100),
]


def render(data, path):
    ages = data["panels"]["native"]["ages"]
    steps = sorted(ages, key=int)
    targets = np.asarray([int(s)*1024/1e6 for s in steps])
    fig, panels = plt.subplots(2, 2, figsize=(9.5, 6.1), sharex=True, layout="constrained")
    for col, width in enumerate(("192", "288")):
        panels[0, col].set_title(f"Decoder width {width}", fontsize=12, fontweight="bold")
        for row, (metric, label, factor) in enumerate(PANELS):
            ax = panels[row, col]
            ax.axhline(0, color="#818692", linewidth=.9, zorder=1)
            for i, (control, (name, color)) in enumerate(CONTROLS.items()):
                d = [ages[t]["within"][width]["contrasts"][control][metric] for t in steps]
                y = np.asarray([x["mean"] for x in d])*factor
                lo, hi = np.asarray([x["source_seed_ci"] for x in d]).T*factor
                offset = (i-1)*.095
                ax.plot(targets+offset, y, color=color, marker="o", markersize=3.5,
                        linewidth=1.3, label=name, zorder=3)
                ax.vlines(targets+offset, lo, hi, color=color, alpha=.65, linewidth=1, zorder=2)
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Supervised targets seen (millions)")
                ax.set_xticks(targets, [f"{x:g}" if x == 0 else f"{x:.2f}" for x in targets])
            ax.grid(axis="y", alpha=.16)
            ax.spines[["top", "right"]].set_visible(False)
    top = panels[0, 0]
    for row in panels:
        lim = [ax.get_ylim() for ax in row]
        for ax in row:
            ax.set_ylim(min(v[0] for v in lim), max(v[1] for v in lim))
    fig.suptitle("What correct address supervision adds during pretraining", fontsize=15, fontweight="bold")
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("figure", type=Path)
    a = p.parse_args()
    render(json.loads(a.summary.read_text()), a.figure)
