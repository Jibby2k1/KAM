"""Visualize the registered six simultaneous fixed-readout layer estimates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


GRADE = "1555645d8a737735c34716f50293f52da0e86ab2ffe59d5aab1b63f8950dc74b"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
GROUP, ATTENTION, MLP = "#58779c", "#00766c", "#a66237"


def panel(axis, title, labels, items, colors):
    axis.set_title(title, color=INK, fontsize=14, fontweight="bold", loc="left", pad=12)
    axis.tick_params(length=0, labelcolor=INK, pad=6)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_ylim(len(labels) - .55, -.55)
    axis.set_xlim(-1.63, .71)
    axis.set_xlabel("Full-minus-small change in projected response", color=SUBTLE, labelpad=9)
    axis.grid(True, axis="x", color=GRID)
    axis.set_axisbelow(True)
    axis.axvline(0, color="#74889f", linewidth=1.02)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row, (status, color) in enumerate(zip(items, colors, strict=True)):
        middle, (lo, hi) = status["mean"], status["simultaneous_paired_ci95"]
        axis.errorbar(middle, row, xerr=[[middle - lo], [hi - middle]], marker="o", capsize=4,
                      color=color, linewidth=1.5, markersize=5)
        axis.annotate(f"{middle:+.2f}", xy=(middle, row), color=color,
                      xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.9)


def plot(payload, output):
    values = payload["analysis"]
    effects = values["W_full_minus_span_primary_bend"]
    groups = values["layer_groups"]
    attention, mlp = values["group_components"][:2]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.05), facecolor="white")
    figure.subplots_adjust(left=.13, right=.973, bottom=.20, top=.72, wspace=.36)
    figure.text(.045, .934, "Attention writes carry much of the measured bend",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .866, "Natural Questions · fixed stock-scaled readout · full edit versus 1/256",
                color=SUBTLE, fontsize=11)
    panel(left, "A  Four consecutive decoder groups",
          ["Layers 17–20", "Layers 21–24", "Layers 25–28", "Layers 29–32"],
          [effects[group] for group in groups], [GROUP] * 4)
    panel(right, "B  Summed across layers 17–32", ["Attention", "MLP"],
          [effects[attention], effects[mlp]], [ATTENTION, MLP])
    figure.text(.045, .075, "Same 16 engineering articles and three fixed fits. All six intervals are simultaneous. "
                "Units are logits per target token per unit edit.", color=SUBTLE, fontsize=8.8)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Natural Questions upstream write decomposition"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.grade.read_bytes()
    if sha256(raw).hexdigest() != GRADE:
        raise ValueError("the figure requires the exact independently graded replay")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
