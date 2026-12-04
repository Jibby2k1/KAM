"""Plot fixed checkpoint pairs without sampling intervals."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EXPECTED = "1cdaa48086e4a09fa1f162f0723cf2fa19e00f1bf406c72dc8eb45b5c0f0ac76"
BLOCKS = [8, 16, 24, 32]
GROUPS = (
    ("same_age_matched_arm_pairs", "Linear vs SiLU, same seed at 256", "#0a8f81", "o"),
    ("within_fit_age_pairs", "Updates 64 vs 256, same fit", "#3a68a4", "s"),
    ("same_age_same_arm_cross_fit_pairs", "Independent seeds, same map at 256", "#b96038", "^"),
)


def select(receipt, block, group):
    return [row for row in receipt["pairs"] if row["block"] == block
            and row["left_precision"] == "stored_fp32" and row["comparison"] == group
            and (row.get("age") == 256 or row.get("ages") == [64, 256])]


def leakage(row):
    fit = row["new_spectrum"]
    return max(fit["left_to_right_relative_up_operator_leakage"],
               fit["right_to_left_relative_up_operator_leakage"])


def make_figure(receipt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#182c42",
                         "axes.labelcolor": "#182c42", "xtick.color": "#344963", "ytick.color": "#344963"})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True, layout=None)
    fig.subplots_adjust(left=.093, right=.985, bottom=.24, top=.73, wspace=.15)
    fig.text(.093, .93, "The write spaces change more over training than across query maps",
             fontsize=17.5, fontweight="bold")
    fig.text(.093, .857, "KAM live-token adapter checkpoints · one dot per fixed checkpoint pair",
             fontsize=10.5, color="#52647a")
    for i, (ax, field, title, xlabel) in enumerate(zip(
            axes, (lambda r: r["operator_gap"], leakage),
            ("Any direction in the write span", "Directions the up matrix can emphasize"),
            ("Largest relative orthogonal displacement", "Largest unmatched output / up-map norm"), strict=True)):
        ax.set_title(title, fontsize=12.5, loc="left", fontweight="bold", pad=13)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_xlim(-.017, 1.03)
        ax.set_xticks(np.arange(0, 1.01, .2))
        ax.set_ylim(3.5, -.6)
        ax.set_yticks(range(4), [str(v) for v in BLOCKS])
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#c0ccd8")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#dce3eb", linewidth=.7)
        for group_index, (group, label, color, marker) in enumerate(GROUPS):
            center = (group_index - 1) * .245
            for y, block in enumerate(BLOCKS):
                pairs = select(receipt, block, group)
                assert len(pairs) == (3 if group_index == 0 else 6)
                values = [field(item) for item in pairs]
                positions = y + center + np.linspace(-.045, .045, len(values))
                ax.scatter(values, positions, s=30, color=color, marker=marker, alpha=.82,
                           linewidths=.45, edgecolors="white", label=label if i == 0 and y == 0 else None)
    axes[0].set_ylabel("Decoder block", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.55, .045), ncol=3,
               frameon=False, fontsize=9, columnspacing=1.4)
    return fig


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("stem", type=Path)
    args = cli.parse_args()
    payload = args.receipt.read_bytes()
    if sha256(payload).hexdigest() != EXPECTED:
        raise ValueError("The exact amplitude-weighted CPU aggregate is required")
    receipt = json.loads(payload)
    fig = make_figure(receipt)
    fig.savefig(args.stem.with_suffix(".png"), dpi=208, facecolor="white")
    fig.savefig(args.stem.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
