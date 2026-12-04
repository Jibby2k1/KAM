"""Render the registered joint-margin result from its authenticated aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter

SOURCE_SHA = "50f85865d078336836b6a2b09f021a9e625c9075674c9ad24183ed3890d4fb6d"
ROLE = "held_double_nuisance"
HEADS = (("silu", "SiLU", "#754991", "o"), ("quadratic", "Quadratic", "#16735A", "s"))
INK, MUTED, GRID, THRESHOLD = "#202A36", "#4E5D6C", "#E3E9ED", "#9C5900"


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Joint-margin result differs from the verified aggregate")
    result = json.loads(raw)
    if (result["study"] != "kam-query-curvature-joint-margin-v1" or len(result["seeds"]) != 12
            or result["groups_per_stage"][ROLE] != 192 or result["bootstrap"]["draws"] != 20_000):
        raise ValueError("Unexpected study, held set, or fit pairing")
    return result


def style_axis(axis, grid):
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.8)
    axis.tick_params(axis="both", length=0, pad=6, labelcolor=MUTED, labelsize=9.2)
    axis.spines[["right", "top", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def learning_curves(axis, result):
    ages = result["ages"][1:]
    for key, _, color, marker in HEADS:
        panel = result["summary"]["colocated"][key][ROLE]
        for loss, style, face in (("pointwise", "--", "white"), ("joint", "-", color)):
            means = panel[loss]["curve_means_by_age"]["strict_quartet_accuracy"][1:]
            axis.plot(ages, means, color=color, linestyle=style, marker=marker, markerfacecolor=face,
                      markeredgewidth=.85, markersize=3.6, linewidth=1.7)
    axis.set_xscale("log", base=2)
    axis.set(xlim=(.83, 303), ylim=(-.035, 1.025), yticks=(0, .25, .50, .75, 1))
    axis.set_xticks((1, 4, 16, 64, 256), ("1", "4", "16", "64", "256"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_xlabel("Training updates (log₂ scale)", color=INK, fontsize=9.7, labelpad=9)
    axis.set_ylabel("Held complete-quartet accuracy", color=INK, fontsize=9.7, labelpad=8)
    style_axis(axis, "y")


def paired_effects(axis, result):
    axis.set(xlim=(-.19, 2.48), ylim=(-.51, 1.62), xticks=(0, .5, 1, 1.5, 2))
    axis.set_yticks((1, 0), [label for _, label, _, _ in HEADS])
    axis.axvline(0, linewidth=1.0, color=MUTED)
    axis.axvline(2, linewidth=1.15, color=THRESHOLD, linestyle=(0, (4, 3)))
    axis.annotate("+2-point minimum", (2, 1.52), xytext=(-5, 0), textcoords="offset points",
                  va="center", ha="right", color=THRESHOLD, fontsize=8.5)
    for y, (key, _, color, marker) in zip((1, 0), HEADS, strict=True):
        row = result["primary"][key]
        mean, lo, hi = [100 * v for v in (row["mean"], *row["paired_simultaneous_95_interval"])]
        axis.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], color=color, fmt=marker, markersize=6.5,
                      markeredgewidth=1.35, elinewidth=1.8, capsize=4)
        axis.annotate(f"{mean:+.2f}", (mean, y), xytext=(0, 11), textcoords="offset points",
                      ha="center", color=color, fontsize=9.1, fontweight="bold")
    axis.set_xlabel("Joint − pointwise learning area (percentage points)", color=INK, fontsize=9.7, labelpad=9)
    style_axis(axis, "x")


def render(result, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (curves, effects) = plt.subplots(1, 2, figsize=(10.4, 4.7), facecolor="white",
                                              gridspec_kw={"width_ratios": [1.16, 1]})
        fig.subplots_adjust(left=.104, right=.946, bottom=.29, top=.76, wspace=.4)
        fig.text(.055, .954, "Joint loss modestly improves two-cue learning", color=INK,
                 va="top", fontsize=17, fontweight="bold")
        fig.text(.055, .882, "Generated retrieval · Both cues in the query · Doubled nuisance · 12 paired fits",
                 color=MUTED, va="top", fontsize=10.2)
        curves.set_title("A  Held learning curves", loc="left", color=INK, fontweight="bold", fontsize=11.5, pad=10)
        effects.set_title("B  Pre-registered learning-area effects", loc="left", color=INK,
                          fontweight="bold", fontsize=11.5, pad=10)
        learning_curves(curves, result)
        paired_effects(effects, result)
        marks = [Line2D([], [], color=color, marker=marker, linestyle="-", markersize=4.2, label=label)
                 for _, label, color, marker in HEADS]
        marks.extend((Line2D([], [], color=MUTED, linestyle="-", label="Joint loss"),
                      Line2D([], [], color=MUTED, linestyle="--", label="Pointwise loss")))
        fig.legend(handles=marks, ncols=2, loc="center", bbox_to_anchor=(.3, .125), frameon=False,
                   labelcolor=MUTED, fontsize=8.8, handlelength=1.6, columnspacing=1.3)
        fig.text(.559, .136, "95% simultaneous intervals over paired fits.", color=MUTED, va="center", fontsize=8.7)
        fig.text(.559, .097, "Both mean gains fall below the 2-point minimum.", color=MUTED, va="center", fontsize=8.7)
        fig.text(.055, .032, "Curve points are means over 12 fits, each scored on 192 held quartets. Learning area integrates accuracy over log₂ updates.",
                 color=MUTED, fontsize=8.5)
        fig.savefig(output.with_suffix(".png"), dpi=240, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("joint-margin.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/query-joint-margin")
    args = parser.parse_args()
    render(read(args.source), args.output)


if __name__ == "__main__":
    main()
