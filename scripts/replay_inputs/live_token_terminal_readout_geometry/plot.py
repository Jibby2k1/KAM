"""Plot the part of native layer-31 write motion visible to the answer axis."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


TEAL, ORANGE, INK, GRAY = "#007e88", "#be5025", "#182e43", "#5d7081"


def plot(record, path):
    cohort = record["results"]["unlinked"]
    ages, arms = record["ages"], record["arms"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    fig.subplots_adjust(top=.81, bottom=.15, left=.105, right=.94, wspace=.40, hspace=.56)
    fig.text(.085, .966, "How much of the write difference reaches the answer direction?",
             va="top", color=INK, weight="bold", fontsize=17)
    fig.text(.085, .912, "Layer 31 · 148 unlinked 2Wiki families · three paired fits",
             va="top", color=GRAY, fontsize=10)

    ax = axes[0, 0]
    base = 100 * record["spherical_reference_fraction"]
    for key, label, color in (("mean", "Both orders averaged", TEAL),
                              ("order_half_gap", "Order-dependent part", ORANGE)):
        series = [cohort["between_arms"][str(age)][key] for age in ages]
        means = np.asarray([v["pooled_fraction"] for v in series]) * 100
        limits = np.asarray([v["pointwise_95"] for v in series]) * 100
        ax.plot(ages, means, color=color, lw=1.8, marker="o", label=label)
        ax.fill_between(ages, limits[:, 0], limits[:, 1], color=color, alpha=.13, lw=0)
    ax.axhline(base, color=GRAY, linestyle=":", label="Spherical reference")
    ax.set(title="SiLU–linear write difference", xlabel="Training update", ylabel="Energy on answer axis (%)",
           xticks=ages, yscale="log")
    ax.yaxis.set_major_locator(FixedLocator([.02, .03, .05, .10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.02f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    x = np.arange(2)
    means, intervals = [], []
    for arm in arms:
        item = cohort["within_arm_64_to_256"][arm]["mean"]
        means.append(100 * item["pooled_fraction"])
        intervals.append([100 * v for v in item["pointwise_95"]])
    for j, (mean, interval, color) in enumerate(zip(means, intervals, (TEAL, ORANGE), strict=True)):
        ax.scatter(j, mean, color=color, s=45)
        ax.vlines(j, *interval, color=color, linewidth=2)
        ax.annotate(f"{mean:.04f}%", (j, mean), xytext=(0, -17),
                    textcoords="offset points", ha="center", color=color, fontsize=9)
    ax.axhline(base, color=GRAY, linestyle=":")
    ax.set(title="Write motion within each arm, 64 → 256", ylabel="Energy on answer axis (%)",
           xticks=x, xticklabels=["Linear", "SiLU"], xlim=(-.42, 1.42), ylim=(0, .028))

    ax = axes[1, 0]
    geom = cohort["write_geometry_without_answer_axis"]
    for key, label, color, style in (("full", "Full writes", TEAL, "-"),
                                     ("without_answer_axis", "Answer axis removed", ORANGE, "--")):
        y = [np.mean([row[key] for row in geom[str(t)].values()]) for t in ages]
        ax.plot(ages, y, label=label, color=color, ls=style, marker="o")
    ax.set(title="Agreement between the two write geometries", xlabel="Training update",
           ylabel="Matched-arm linear CKA", xticks=ages)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    for j, (label, color) in enumerate(zip(("Linear", "SiLU"), (TEAL, ORANGE), strict=True)):
        for key, line in (("full_merge", "-"), ("without_axis_merge", "--")):
            vals = [np.mean([row[key][j] for row in geom[str(age)].values()]) for age in ages]
            ax.plot(ages, vals, marker="o", color=color, ls=line,
                    label=label if key == "full_merge" else None)
    ax.set(title="When nearby write profiles connect", xlabel="Training update",
           ylabel="Median merge / early RMS distance", xticks=ages)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.085, .060,
             "Dashed curves remove the answer axis. Bands and vertical intervals resample whole families with the three fits fixed.",
             color=GRAY, fontsize=8.9)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=170,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("aggregate", type=Path)
    p.add_argument("plot", type=Path)
    args = p.parse_args()
    plot(json.loads(args.aggregate.read_bytes()), args.plot)
