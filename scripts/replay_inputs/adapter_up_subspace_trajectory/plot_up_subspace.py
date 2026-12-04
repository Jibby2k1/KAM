"""Plot checkpoint-only output-span overlap from the released CPU receipt."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


INK, GRAY, GRID = "#24374d", "#506174", "#dbe4e9"
COLORS = {"top4-linear": "#26639b", "top4-silu": "#b85a27"}
LABELS = {"top4-linear": "Linear query", "top4-silu": "SiLU query"}


def axes_style(axis):
    axis.grid(axis="y", color=GRID, lw=.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(length=0, pad=7, labelcolor=INK)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def draw(result):
    if (result["checkpoint_count"] != 24 or result["inference_run"] or result["model_loaded"]
            or result["outcomes_opened"]):
        raise ValueError("Only the checkpoint-only aggregate is permitted")
    states = result["axes"]
    first_site = next(row for row in result["sites"] if row["block"] == 16)
    focus = first_site["representations"]["stored_fp32"]
    ages = states["ages"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.05))
        fig.subplots_adjust(left=.095, right=.966, top=.73, bottom=.255, wspace=.30)
        fig.text(.095, .926, "How the learned adapter output planes move", weight="bold", fontsize=21)
        fig.text(.095, .867, "KAM live-token checkpoints · three paired fits · 64-dimensional output spans", color=GRAY)
        for arm, color in COLORS.items():
            series = [[1.0]] + [
                [row["affinity"] for row in focus["within_fit_age_pairs"]
                 if row["arm"] == arm and row["ages"] == [ages[0], t]] for t in ages[1:]
            ]
            if any(len(values) != 3 for values in series[1:]):
                raise ValueError("Incomplete block-16 age comparison")
            label = LABELS[arm]
            left.fill_between(ages, [min(x) for x in series], [max(x) for x in series], color=color, alpha=.14)
            linear = arm == "top4-linear"
            left.plot(ages, [fmean(values) for values in series], color=color, marker="o" if linear else "s",
                      ls="-" if linear else "--", markerfacecolor=color if linear else "none",
                      lw=1.6, ms=5 if linear else 8, label=label)
        left.set_title("A   Block 16 compared with update 64", loc="left", weight="bold", pad=12)
        left.set_xticks(ages)
        left.set_xlabel("Checkpoint update")
        left.set_ylabel("Subspace overlap")
        left.set_ylim(0.0, 1.05)
        axes_style(left)
        left.legend(loc="lower left", frameon=False, fontsize=9)

        bars = {"Paired query maps": [], "Independent fits": []}
        for site in result["sites"]:
            measure = site["representations"]["stored_fp32"]
            same = [row["affinity"] for row in measure["same_age_matched_arm_pairs"] if row["age"] == ages[-1]]
            distinct = [row["affinity"] for row in measure["same_age_same_arm_cross_fit_pairs"] if row["age"] == ages[-1]]
            if len(same) != 3 or len(distinct) != 6:
                raise ValueError("Incomplete late output subspace comparison")
            bars["Paired query maps"].append(fmean(same))
            bars["Independent fits"].append(fmean(distinct))
        labels = states["blocks"]
        for offset, (label, data), color in zip((-.16,.16), bars.items(), ("#5a7293", "#4f806b"), strict=True):
            right.bar([i+offset for i in range(len(labels))], data, width=.3, color=color, label=label, zorder=3)
        chance = result["random_plane_reference"]["expected_affinity"]
        right.axhline(chance, color=GRAY, ls="--", lw=1.1, zorder=4)
        right.set_title("B   Output spans at update 256", loc="left", weight="bold", pad=12)
        right.set_xticks(range(len(labels)), [str(n) for n in labels])
        right.set_xlabel("Decoder block")
        right.set_ylim(0., 1.05)
        axes_style(right)
        right.legend(loc="upper left", bbox_to_anchor=(0.0, -.25), frameon=False, fontsize=8.8, ncol=2)
        fig.text(.095, .055, "Shading spans the three paired fits. The dashed line gives the isotropic rank-64 reference (64/4,096).",
                 color=GRAY, fontsize=9.3)
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("output_prefix", type=Path)
    args = cli.parse_args()
    with args.receipt.open() as stream:
        receipt = json.load(stream)
    fig = draw(receipt)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=180, metadata={"Software": "KAM research"})
    fig.savefig(args.output_prefix.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": None})


if __name__ == "__main__":
    main()
