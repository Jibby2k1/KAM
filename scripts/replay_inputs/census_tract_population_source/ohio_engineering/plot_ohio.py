"""Plot verified Ohio constrained selections and balanced target locations."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EXPECTED = "aae97d84356be484c727ac5603b754b7c01b80279fec1c852946f650fd85f36e"
LETTERS = ["A", "B", "C"]
CHOSEN = LETTERS + ["tie"]
COLORS = ["#b86132", "#206f94", "#088b78", "#9baabc"]


def figure(result):
    model = result["model"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#142a40",
                         "axes.labelcolor": "#142a40", "xtick.color": "#324964", "ytick.color": "#324964"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.15, 4.30))
    fig.subplots_adjust(left=.09, right=.985, bottom=.26, top=.74, wspace=.25)
    fig.text(.09, .92, "Every wrong choice without a tie is A", fontsize=17.5, fontweight="bold")
    fig.text(.09, .855, "Ohio Census engineering cohort · 864 fixed presentations in 24 county families",
             color="#50627a", fontsize=10.5)

    matrix = np.array([[sum(model["assignment_orbits"][orbit]["by_gold_letter"][gold]["choice_counts"][chosen]
                           for orbit in ("even", "odd")) for chosen in CHOSEN] for gold in LETTERS])
    assert (matrix.sum(axis=1) == 288).all()
    start = np.zeros(3)
    left.set_title("Choice restricted to A, B or C", fontsize=12.5, loc="left", fontweight="bold", pad=12)
    for label, color, cells in zip(CHOSEN, COLORS, matrix.T, strict=True):
        shares = 100 * cells / 288
        left.barh(np.arange(3), shares, left=start, label=label.capitalize(), color=color, height=.55)
        for i, (count, share) in enumerate(zip(cells, shares, strict=True)):
            if share >= 22:
                left.text(start[i] + share / 2, i, str(count), color="white", ha="center", va="center",
                          fontweight="bold")
        start += shares
    left.set_yticks(np.arange(3), [f"Gold {s}" for s in LETTERS])
    left.invert_yaxis()
    left.set_xlabel("Share of 288 views for each correct letter")
    left.legend(ncol=4, loc="upper center", bbox_to_anchor=(.54, -.22), frameon=False, handlelength=1.0)

    correct = [j["strict_choice"]["correct"] for j in model["by_target_position"]]
    assert all(j["strict_choice"]["total"] == 216 for j in model["by_target_position"])
    right.set_title("Accuracy by printed target row", fontsize=12.5, loc="left", fontweight="bold", pad=12)
    bars = right.barh(np.arange(4), 100 * np.array(correct)/216, height=.52, color="#206f94")
    right.bar_label(bars, labels=[f"{n/216:.1%}" for n in correct], padding=5, fontsize=9, color="#182e46")
    right.set_yticks(np.arange(4), [f"Row {i}" for i in range(1, 5)])
    right.invert_yaxis()
    right.set_xlabel("Strict choice accuracy across 216 views per row")

    for ax in (left, right):
        ax.set_xlim(0, 104)
        ax.set_xticks(np.arange(0, 101, 25), [f"{s}%" for s in range(0, 101, 25)])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9c7d6")
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e9ef", linewidth=.75)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_json", type=Path)
    parser.add_argument("stem", type=Path)
    args = parser.parse_args()
    data = args.safe_json.read_bytes()
    if sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Input differs from the exact Ohio engineering grade")
    result = json.loads(data)
    fig = figure(result)
    fig.savefig(args.stem.with_suffix(".png"), dpi=208, facecolor="white")
    fig.savefig(args.stem.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
