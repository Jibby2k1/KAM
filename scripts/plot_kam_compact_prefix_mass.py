#!/usr/bin/env python3
"""Plot layerwise reference mass and headwise shortlist retention after padding."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter


def plot(source, destination):
    report = json.loads(source.read_bytes())
    assert report["protocol"] == "kam-compact-prefix-evidence-mass-v1"
    protected = report["readers"]["protected"]
    support = report["groups"].index("support")
    ink, muted, teal, rust = "#182637", "#53657d", "#00696e", "#975619"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "xtick.color": muted,
                        "ytick.color": muted, "axes.labelcolor": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 5.65), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.092, right=.95, bottom=.20, top=.75, wspace=.33)
    fig.text(.04, .94, "How an 8K prefix changes attention to fixed evidence", size=20, weight="bold")
    fig.text(.041, .88, "First response query  ·  Protected reader  ·  64 intact prompts and three checkpoints", color=muted, size=10)
    layers = np.arange(1, 33)
    values = {}
    for width, label, color in (("1024", "1K", teal), ("8192", "8K", rust)):
        rows = [v["support"] for v in protected[width]["by_layer"]]
        assert len(rows) == len(layers)
        left.plot(layers, [v["dense_mass"] for v in rows], color=color, linewidth=2.0, label=f"{label} dense reference")
        left.plot(layers, [v["retained_mass"] for v in rows], color=color, linewidth=1.5, linestyle="--", label=f"{label} kept by shortlist")
        values[width] = np.asarray(protected[width]["head_means"])[:, :, support, 1]
        assert values[width].shape == (32, 32)
    left.set_title("Support probability mass by layer", loc="left", pad=11, weight="bold")
    left.set(xlabel="Layer", ylabel="Dense-reference probability mass", xlim=(1, 32), ylim=(0, None))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xticks([1, 8, 16, 24, 32])
    left.grid(axis="y", color="#e1e7ef", linewidth=.8)
    left.legend(loc="upper right", frameon=False, fontsize=8.4, ncol=1)
    for side in ("top", "right"):
        left.spines[side].set_visible(False)

    change = (values["8192"] - values["1024"]) * 100
    limit = max(float(np.max(np.abs(change))), 1.)
    img = right.imshow(change.T, origin="lower", aspect="auto", cmap="RdBu",
                       norm=TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit), interpolation="nearest")
    right.set_title("Change in retained support mass by head", loc="left", pad=11, weight="bold")
    right.set(xlabel="Layer", ylabel="Query head")
    right.set_xticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
    right.set_yticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
    cbar = fig.colorbar(img, ax=right, shrink=.9, pad=.025)
    cbar.set_label("8K minus 1K (points)", size=9)
    fig.text(.041, .068, "Kept mass sums that same dense-reference probability only over selected blocks. It is measured before sparse renormalization.",
             color=muted, size=8.5)
    fig.savefig(destination,dpi=185,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("image", type=Path)
    args = p.parse_args()
    plot(args.summary, args.image)
