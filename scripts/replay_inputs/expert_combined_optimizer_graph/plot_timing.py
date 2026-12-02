"""Draw the paired full-optimizer wall clocks from the E306 verifier."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ARMS = {
    "stock": ("Stock KAM", "#6a5144"),
    "fixed": ("Stable ordered KAM", "#81705f"),
    "tiled": ("Tiled routing", "#786397"),
    "indexed": ("Indexed final position", "#3b807b"),
    "combined": ("Combined KAM", "#00635a"),
    "T1": ("Widened dot", "#315a8d"),
}
PAPER = "#fbf8f1"
INK = "#252722"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=Path(__file__).with_name("verified-e306.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcome = json.loads(args.receipt.read_text())
    if not outcome["timing_release_eligible"]:
        raise ValueError("A complete verified timing receipt is required")

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), dpi=180)
    fig.patch.set_facecolor(PAPER)
    fig.subplots_adjust(left=.227, right=.966, top=.748, bottom=.24, wspace=.26)
    heights = tuple(range(len(ARMS) - 1, -1, -1))
    for index, (axis, width) in enumerate(zip(axes, ("48", "80"))):
        axis.set_facecolor(PAPER)
        axis.axhspan(.68, 1.32, facecolor="#e4efdf", zorder=0)
        axis.set_ylim(-.44, 5.44)
        axis.set_xlim(1.0, 5.0)
        axis.set_title(f"{width} tokens", loc="left", fontsize=13, fontweight="bold", pad=10)
        axis.xaxis.set_major_locator(MultipleLocator(1))
        axis.grid(axis="x", color="#ddd9cc", linewidth=.65)
        axis.spines[["bottom", "left", "right", "top"]].set_visible(False)
        label_text = [label for label, _ in ARMS.values()] if index == 0 else [""] * len(ARMS)
        axis.set_yticks(heights, label_text, fontsize=10)
        axis.tick_params(axis="both", length=0, colors=INK, pad=6)
        observed = [r["timing"]["wall_ms_per_update"]["by_arm"]
                    for r in outcome["widths"][width]["by_seed"].values()]
        for height, (arm, (_, hue)) in zip(heights, ARMS.items()):
            left, right = sorted(row[arm]["median_ms_per_update"] for row in observed)
            axis.plot((left, right), (height, height), color=hue, linewidth=3, solid_capstyle="round", zorder=2)
            axis.scatter((left, right), (height, height), c=hue, s=32 if arm == "combined" else 23,
                         edgecolors=PAPER, linewidths=.6, zorder=3)
            axis.text(right + .11, height, f"{(left + right) / 2:.2f}", fontsize=9,
                      va="center", color=hue, fontweight="bold" if arm == "combined" else "normal")

    fig.text(.033, .922, "Exact optimizer timing on NVIDIA L4", fontsize=22, fontweight="bold")
    fig.text(.034, .848, "Batch 64 · BF16 · one final-token target per sequence", fontsize=12, color="#595b52")
    fig.text(.6, .145, "Wall milliseconds per update · lower is faster", ha="center", fontsize=10.5)
    fig.text(.034, .052, "Endpoints show the two paired seed medians. Labels show their average.", fontsize=9,
             color="#595b52")
    fig.savefig(args.output, facecolor=PAPER, metadata={"Title": "Exact optimizer timing on NVIDIA L4"})


if __name__ == "__main__":
    main()
