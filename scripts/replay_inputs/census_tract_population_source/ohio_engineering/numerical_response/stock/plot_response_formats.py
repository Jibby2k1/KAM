"""Plot the independently graded Ohio response format counts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


GRADE = "c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d"
LABELS = ("Bare A/B/C", "Assistant starts  \"Answer:\"", "Digits only")
ORDER = ("original_abc", "answer_prefill_abc", "direct_decimal")
INK = "#1e2a3a"
SUBTLE = "#536479"
COLORS = ("#4e7093", "#00766c", "#a15b2a")


def draw_panel(axis, title, rows, field, legend=False):
    axis.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=13)
    axis.set_yticks(range(len(rows)), LABELS)
    axis.tick_params(length=0, labelsize=10, labelcolor=INK, pad=7)
    axis.set_xlim(-0.015, 1.19)
    axis.set_ylim(2.55, -0.62)
    axis.xaxis.set_major_formatter(PercentFormatter(1, 0))
    axis.set_xticks([0, .25, .5, .75, 1])
    axis.grid(axis="x", color="#e0e7ee")
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)

    for y, (row, color) in enumerate(zip(rows, COLORS, strict=True)):
        count = field(y, row)
        value = count["correct"] / count["total"]
        axis.hlines(y, 0, value, color=color, linewidth=10)
        if value == 0:
            axis.plot(0, y, marker="o", markersize=5, color=color)
        axis.text(value + .025, y, f"{count['correct']}/{count['total']}", va="center", ha="left",
                  fontsize=10, color=INK, fontweight="bold")
        if legend and y < 2:
            strict = row["all_views"]["strict_menu"]
            fraction = strict["correct"] / strict["total"]
            axis.plot(fraction, y + 0.26, marker="D", markersize=5, markeredgewidth=1.4,
                      markeredgecolor=SUBTLE, markerfacecolor="white", linestyle="none")
            axis.text(fraction + .022, y + 0.26, f"{strict['correct']}/{strict['total']} strict",
                      va="center", color=SUBTLE, fontsize=8)


def exact_response(index, result):
    count = "complete_exact_decimal" if index == 2 else "unrestricted_exact_first_token"
    return result["all_views"][count]


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path, help="Figure path without suffix")
    args = cli.parse_args()
    payload = args.grade.read_bytes()
    if sha256(payload).hexdigest() != GRADE:
        raise ValueError("expected the exact independent grade")
    rows = [json.loads(payload)["by_format"][name] for name in ORDER]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(13.5, 4.65), facecolor="white", sharey=True)
    figure.subplots_adjust(left=0.177, right=0.98, bottom=0.20, top=0.70, wspace=0.25)
    figure.text(.043, .925, "The answer prefix recovered fact binding",
                color=INK, fontsize=22, fontweight="bold")
    figure.text(.043, .853, "Untouched Llama · 24 fresh Ohio county families · each scored in all three formats",
                color=SUBTLE, fontsize=11)
    draw_panel(left, "Correct required response", rows, exact_response, legend=True)
    draw_panel(right, "All 36 views correct per family", rows, lambda _, row: row["complete_36_exact_families"])
    right.tick_params(labelleft=False)
    figure.text(.043, .063, "Letters are exact first tokens. A digits-only response must be a complete, "
                "correct integer with native termination.", fontsize=9.5, color=SUBTLE)
    figure.savefig(args.output.with_suffix(".png"), dpi=176, metadata={"Software": "KAM figure replay"})
    figure.savefig(args.output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                             "Title": "Ohio response format comparison"})
    plt.close(figure)


if __name__ == "__main__":
    main()
