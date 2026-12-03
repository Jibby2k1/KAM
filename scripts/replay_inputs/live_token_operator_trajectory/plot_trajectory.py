"""Plot the live-token operator trajectory from the aggregate HPG receipt."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


AGES = (64, 128, 192, 256)
STYLES = {
    "soft-linear": ("Soft · linear", "#21668a", "-", "o", 5.0, "#21668a"),
    "soft-silu": ("Soft · SiLU", "#17466d", (0, (2.5, 2.2)), "s", 4.1, "white"),
    "top4-linear": ("Top-four · linear", "#a54927", "-", "^", 5.6, "#a54927"),
    "top4-silu": ("Top-four · SiLU", "#8d3518", (0, (2.5, 2.2)), "D", 4.2, "white"),
}
PANELS = (
    ("A  Value-map displacement", "Relative to step 64 (%)", "ov_relative_to_64", 100,
     (-5, 80), (0, 25, 50, 75), "%d"),
    ("B  Even energy in query branch", "Share of branch energy (%)", "q_even_branch_energy_fraction", 100,
     (-0.6, 8.1), (0, 2, 4, 6, 8), "%d"),
    ("C  Held PG-19 loss", "NLL (nats/token)", "pg19_nll", 1,
     (2.6085, 2.6160), (2.609, 2.611, 2.613, 2.615), "%.3f"),
    ("D  Held HotpotQA retrieval", "Correct in both orders (%)", "hotpot_strict", 100,
     (65.9, 70.3), (66, 67, 68, 69, 70), "%d"),
)


def plot(source, output_prefix):
    with source.open() as handle:
        receipt = json.load(handle)
    if tuple(receipt["ages"]) != AGES or set(receipt["arms"]) != set(STYLES):
        raise ValueError("unexpected live-token trajectory roster")
    results = receipt["age_by_arm"]
    if set(results) != set(map(str, AGES)):
        raise ValueError("all four frozen ages are required")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": "#162b38",
        "text.color": "#162b38",
        "axes.edgecolor": "#74858e",
        "axes.linewidth": .65,
        "xtick.color": "#344c59",
        "ytick.color": "#344c59",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.35), sharex=True)
    fig.subplots_adjust(left=.118, right=.971, top=.943, bottom=.235, hspace=.45, wspace=.43)

    for ax, (title, y_label, key, scale, bounds, ticks, formatter) in zip(axes.flat, PANELS, strict=True):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.4, pad=9)
        for order, (arm, style) in enumerate(STYLES.items()):
            label, color, line, marker, size, fill = style
            values = [results[str(age)][arm][key] * scale for age in AGES]
            ax.plot(AGES, values, color=color, linestyle=line, linewidth=1.5,
                    marker=marker, markersize=size, markerfacecolor=fill,
                    markeredgewidth=.9, label=label, zorder=3 + order)
        ax.set_xlim(51, 269)
        ax.set_ylim(*bounds)
        ax.set_ylabel(y_label, labelpad=6)
        ax.xaxis.set_major_locator(FixedLocator(AGES))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter(formatter))
        ax.grid(axis="y", color="#e0e8eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)

    axes[1, 0].set_xlabel("Optimizer step", labelpad=6)
    axes[1, 1].set_xlabel("Optimizer step", labelpad=6)
    axes[0, 1].text(0.50, .178, "Both linear variants = 0%", transform=axes[0, 1].transAxes,
                    ha="center", color="#455965", fontsize=7.45)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .093), ncols=4,
               frameon=False, fontsize=8.45, handlelength=2.35, columnspacing=1.58)

    before, after = results["64"], results["256"]
    less = sum(after[arm]["hotpot_strict"] < before[arm]["hotpot_strict"] for arm in STYLES)
    top4_silu_gain = 100 * (after["top4-silu"]["hotpot_strict"] - before["top4-silu"]["hotpot_strict"])
    fig.text(.118, .062, "Means over three fixed fits. Panel B uses a synthetic antipodal probe.",
             fontsize=7.65, color="#455965")
    fig.text(.118, .032,
             f"HotpotQA fell in {less} of 4 variants from step 64 to 256. Top-four SiLU rose {top4_silu_gain:.2f} points.",
             fontsize=7.65, color="#455965")

    prefix = str(output_prefix)
    fig.savefig(prefix + ".pdf", metadata={"Title": "Live-token operator and held evaluation trajectories",
                                           "CreationDate": None, "ModDate": None})
    fig.savefig(prefix + ".png", dpi=320, metadata={"Title": "Live-token operator and held evaluation trajectories"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("receipt", type=Path, nargs="?", default=here / "trajectory.safe.json")
    parser.add_argument("output_prefix", type=Path, nargs="?",
                        default=here.parents[2] / "docs" / "demo" / "media" / "live-token-operator-trajectory")
    args = parser.parse_args()
    plot(args.receipt, args.output_prefix)
