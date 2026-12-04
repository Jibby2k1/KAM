"""Render the registered paired amplitude effects and colocated acquisition curves."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter


SOURCE_SHA256 = "a77bd6f6ea87b00208292f6e033bac4c9aca6934861cd3167d183182dc5e4683"
INK, MUTED, GRID = "#202a36", "#505e6b", "#e3e9ed"
SILU, QUADRATIC = "#8556a0", "#217357"
CONTRASTS = (
    ("amplified_minus_original_silu", "SiLU 2× − 1×", SILU),
    ("original_minus_attenuated_quadratic", "Quadratic 1× − ½×", QUADRATIC),
)
LANES = (("colocated", "Both in query", "o", .17, "paired_simultaneous_95_interval"),
         ("split", "Split between query and key", "D", -.17, "paired_pointwise_95_interval"))
CURVES = (("silu_double", "SiLU 2×", SILU, "o", True), ("silu", "SiLU 1×", SILU, "o", False),
          ("quadratic", "Quadratic 1×", QUADRATIC, "s", True),
          ("quadratic_half", "Quadratic ½×", QUADRATIC, "s", False))


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Amplitude result differs from the frozen aggregate")
    result = json.loads(raw)
    if (result["study"] != "kam-query-curvature-amplitude-v1" or result["protocol_commit"] != "2d51c68e"
            or result["stored_checkpoints"] != 1_344 or len(result["seeds"]) != 12
            or result["groups_per_seed_and_role"]["held"] != 192 or result["bootstrap"]["paired_seed_draws"] != 20_000
            or result["ages"][0] != 0 or result["ages"][-1] != 256):
        raise ValueError("Frozen checkpoint, source or seed roster changed")
    return result


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=6, labelcolor=MUTED, labelsize=9.3)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def forest(ax, result):
    ax.axhline(0.5, color=GRID, linewidth=.85, zorder=0)
    ax.axvline(0, color=MUTED, linewidth=.95, zorder=1)
    ax.set(xlim=(-9, 14.7), ylim=(-.57, 1.57), xticks=(-8, -4, 0, 4, 8, 12))
    ax.set_yticks((1, 0), [caption for _, caption, _ in CONTRASTS])
    for y, (name, _, color) in zip((1, 0), CONTRASTS, strict=True):
        for lane, _, mark, offset, interval in LANES:
            row = result["contrasts"][lane][name]
            value, low, high = (100 * x for x in (row["mean"], *row[interval]))
            if not (all(map(math.isfinite, (value, low, high))) and low <= value <= high):
                raise ValueError("Invalid paired interval")
            ax.errorbar(value, y + offset, xerr=[[value - low], [high - value]], fmt=mark, color=color,
                        markerfacecolor=color if lane == "colocated" else "white", markeredgewidth=1.25,
                        markersize=6.4, elinewidth=1.65, capsize=3.2, zorder=3)
            stamp = f"{value:+.2f}".replace("-", "−")
            near_zero = -1.5 < value < 0
            ax.annotate(stamp, (value, y + offset), xytext=(3 if near_zero else 0, -14 if lane == "split" else 9),
                        textcoords="offset points", ha="right" if near_zero else "center", color=color, fontsize=8.7)
    ax.set_xlabel("Change in held accuracy area (percentage points)", color=INK, fontsize=9.3, labelpad=7)
    style_axis(ax, "x")


def acquisition(ax, result):
    ages = result["ages"][1:]
    for arm, caption, color, mark, high_gain in CURVES:
        path = [[result["by_seed"][str(seed)]["colocated"][arm][str(age)]["held"]["strict_quartet_accuracy"]
                 for seed in result["seeds"]] for age in ages]
        if any(not 0 <= accuracy <= 1 for group in path for accuracy in group):
            raise ValueError("Invalid held complete-quartet accuracy")
        ax.plot(ages, [mean(group) for group in path], color=color, marker=mark, markersize=3.7,
                markerfacecolor=color if high_gain else "white", markeredgewidth=.85,
                linewidth=1.52, linestyle="-" if high_gain else "--", label=caption, zorder=2)
    ax.set_xscale("log", base=2)
    ax.set(xlim=(.84, 299), ylim=(-.025, 1.025), yticks=(0, .25, .5, .75, 1))
    ax.set_xticks((1, 4, 16, 64, 256), ("1", "4", "16", "64", "256"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Training updates (log₂ scale)", color=INK, fontsize=9.5, labelpad=7)
    ax.set_ylabel("Held complete-quartet accuracy", color=INK, fontsize=9.5, labelpad=8)
    style_axis(ax, "y")


def render(result, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (effects, curves) = plt.subplots(1, 2, figsize=(10.25, 5.35), facecolor="white",
                                              gridspec_kw={"width_ratios": [1.0, 1.12]})
        fig.subplots_adjust(left=.174, right=.962, bottom=.257, top=.750, wspace=.44)
        fig.text(.064, .944, "Even amplitude changes learning in opposite directions", color=INK,
                 fontsize=16.9, fontweight="bold", va="top")
        fig.text(.064, .873, "Generated two-factor retrieval · 12 paired fits · 192 held quartets per fit and placement",
                 color=MUTED, fontsize=10.1, va="top")
        effects.set_title("Paired learning-curve effects", loc="left", color=INK,
                          fontsize=11.1, fontweight="bold", pad=11)
        curves.set_title("Acquisition with both factors in the query", loc="left", color=INK,
                         fontsize=11.1, fontweight="bold", pad=11)
        forest(effects, result)
        acquisition(curves, result)
        marks = [Line2D([], [], marker=mark, markersize=5.5, linestyle="none", color=INK,
                        markerfacecolor=INK if lane == "colocated" else "white", label=label)
                 for lane, label, mark, _, _ in LANES]
        fig.legend(handles=marks, ncols=1, loc="center", bbox_to_anchor=(.323, .137), frameon=False,
                   handletextpad=.45, labelspacing=.44, labelcolor=MUTED, fontsize=8.8)
        handles, labels = curves.get_legend_handles_labels()
        fig.legend(handles, labels, ncols=2, loc="center", bbox_to_anchor=(.793, .137), frameon=False,
                   handlelength=1.55, handletextpad=.45, labelspacing=.44, labelcolor=MUTED, fontsize=8.8)
        fig.text(.064, .064, "Colocated 95% intervals are simultaneous across both primary contrasts. Split intervals are pointwise.",
                 color=MUTED, fontsize=8.7)
        fig.text(.064, .032, "Curve markers show scored held checkpoints. The area metric gives equal weight to equal log-update spans.",
                 color=MUTED, fontsize=8.7)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("gain-results.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/query-curvature-amplitude")
    args = parser.parse_args()
    render(read(args.source), args.output)


if __name__ == "__main__":
    main()
