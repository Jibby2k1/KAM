"""Plot the exact published Natural Questions frozen-reader aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


GRADE = "fabc13c877840ce04869b9914ce1701f192e6cad15b098577a15f70e5784fc46"
INK = "#1e2a3a"
SUBTLE = "#536479"
NATIVE = "#00766c"
SHADOW = "#31689c"
VJP = "#824788"
GATE = "#a14f1a"


def estimate(axis, row, y, color, *, simultaneous=False, hollow=False, label=None):
    estimator = "paired_simultaneous_ci95" if simultaneous else "paired_pointwise_ci95"
    mean = row["mean"]
    lo, hi = row[estimator]
    axis.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o",
                  color=color, markeredgecolor=color, markerfacecolor="white" if hollow else color,
                  markeredgewidth=1.5, markersize=7, linewidth=1.8, capsize=3.2, label=label, zorder=3)


def style_axis(axis, title, labels, limits):
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=13)
    axis.set_yticks(list(range(len(labels))), labels)
    axis.set_ylim(len(labels) - 0.45, -0.55)
    axis.set_xlim(*limits)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", length=0, labelcolor=INK, pad=6, labelsize=10)
    axis.grid(axis="x", color="#e1e8ee", linewidth=0.85)
    axis.axvline(0, linewidth=1.2, color="#76899e")
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(analysis, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(13.0, 4.65), facecolor="white",
                                        gridspec_kw={"width_ratios": [1.12, 1]})
    figure.subplots_adjust(left=0.12, right=0.976, bottom=0.235, top=0.70, wspace=0.57)
    figure.text(0.045, 0.925, "What the reader could use, and what the adapter supplied",
                fontsize=20, fontweight="bold", color=INK)
    figure.text(0.045, 0.855, "Natural Questions · same lower-radius edits in untouched Llama after block 16",
                fontsize=11, color=SUBTLE)

    style_axis(left, "A  Answer-informed interventions", ("Full write space", "Adapter write span"), (-0.10, 2.70))
    for y, arm in enumerate(("oracle_full", "oracle_span")):
        for offset, kind, color, label in (
            (-0.18, "predicted", VJP, "Stock gradient prediction"),
            (0, "shadow", SHADOW, "FP32 finite edit"),
            (0.18, "native", NATIVE, "BF16 finite edit"),
        ):
            estimate(left, analysis["arm_odd_responses"][kind][arm]["W"], y + offset, color,
                     hollow=kind == "predicted", label=label if y == 0 else None)
    left.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    left.set_xlabel("Two-sided answer-score gain (nats/token)", color=SUBTLE, labelpad=8)
    legend_artists, legend_labels = left.get_legend_handles_labels()
    figure.legend(legend_artists, legend_labels, frameon=False, loc="upper left",
                  bbox_to_anchor=(0.045, 0.822), fontsize=9, ncol=3,
                  columnspacing=1.25, handletextpad=0.45, handlelength=1.5, borderaxespad=0)

    style_axis(right, "B  Input-only directions",
               ("Projected residual\nminus fitted write", "Projected residual\nminus random write"),
               (-0.0046, 0.0146))
    right.axvline(.01, color=GATE, lw=1.5, linestyle=(0, (4, 3)))
    right.text(.01035, 1.35, "Materiality floor", fontsize=8.6, color=GATE, ha="left")
    for y, key in enumerate(("projected_x_minus_projected_u", "projected_x_minus_random_span")):
        estimate(right, analysis["primary_native_W"][key], y, NATIVE, simultaneous=True)
    right.set_xticks([-.004, 0, .004, .008, .012])
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3f}".replace("-", "−")))
    right.set_xlabel("Difference in BF16 answer-score gain (nats/token)", color=SUBTLE, labelpad=8)
    figure.text(0.045, 0.051,
                "16 development articles, three fixed fits. Paired whole-article 95% intervals "
                "(pointwise in A, simultaneous in B). Witness bank only.",
                fontsize=9, color=SUBTLE)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=180, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "KAM Natural Questions write directions"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path, help="Figure path without a suffix")
    args = cli.parse_args()
    payload = args.grade.read_bytes()
    if sha256(payload).hexdigest() != GRADE:
        raise ValueError("the exact independent grade is required")
    plot(json.loads(payload)["analysis"], args.output)


if __name__ == "__main__":
    main()
