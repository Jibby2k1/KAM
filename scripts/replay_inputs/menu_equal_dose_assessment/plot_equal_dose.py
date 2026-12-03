"""Draw paired contrasts from the sealed equal-dose Llama assessment."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).with_name("receipts") / "assessment-grade.safe.json"
    estimates = json.loads(source.read_bytes())["descriptive_paired_estimates"]
    ordered = [
        ("Earlier band", "g_A", "#185b9e"), ("Later band", "g_B", "#185b9e"),
        ("Pooled menu effect", "C", "#185b9e"), ("Global signed sham", "C_global", "#a34f1b"),
        ("64-coordinate sham", "C_block", "#a34f1b"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                         "text.color": "#162641", "axes.labelcolor": "#203b61",
                         "xtick.color": "#203b61", "ytick.color": "#203b61"})
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=180, facecolor="white")
    fig.subplots_adjust(left=.30, right=.96, top=.79, bottom=.26)
    ax.set_facecolor("#f4f7fb")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cad6e8")
    ax.tick_params(axis="both", length=0)
    ax.set_yticks(range(len(ordered)), [label for label, _, _ in ordered])
    ax.invert_yaxis()
    ax.set_xlim(-.025, 1.08)
    ax.set_xticks([0, .25, .5, .75, 1.0])
    ax.set_xlabel("Menu minus neutral effect (logits)", labelpad=8)
    ax.grid(axis="x", color="#d8e4f3", linewidth=1)
    ax.axvline(1.0, color="#597495", linestyle="--", linewidth=1.8)
    ax.annotate("Registered one-logit target", (1.0, 1.045), xycoords=("data", "axes fraction"),
                ha="right", va="bottom", fontsize=11, color="#435f83")
    for index, (_, key, color) in enumerate(ordered):
        mean = estimates[key]["mean_logits"]
        lo, hi = estimates[key]["descriptive_paired_95_logits"]
        ax.errorbar(mean, index, xerr=[[mean-lo], [hi-mean]], fmt="o", color=color,
                    linewidth=2.1, capsize=4, markersize=7)
        ax.text(hi+.02, index, f"{mean:.3f}", ha="left", va="center", fontsize=11, color=color,
                fontweight="bold")
    fig.text(.05, .92, "Menu preference at a shared low write dose", fontsize=21, fontweight="bold")
    fig.text(.05, .06, "128 fresh generated families. Bars show descriptive paired 95% intervals.",
             fontsize=11, color="#435f83")
    fig.savefig(args.output, facecolor=fig.get_facecolor(), metadata={})
    plt.close(fig)


if __name__ == "__main__":
    main()
