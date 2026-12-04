"""Visualize the released frozen-suffix mechanism grade."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


INK, SECONDARY, GRID = "#24374d", "#506174", "#dbe4e9"
NAVY, SIENNA, TEAL = "#235d9b", "#ad5329", "#367869"
PRIMARY = (
    ("Native BF16 effect", "native", NAVY),
    ("FP32 local prediction", "predicted", SIENNA),
    ("Total prediction error", "native_minus_predicted", TEAL),
    ("FP32 finite remainder", "shadow_minus_predicted", TEAL),
    ("Native − FP32 path", "native_minus_shadow", TEAL),
)


def marker(axis, y, entry, interval, color, symbol="o"):
    bounds = entry[interval]
    axis.hlines(y, *bounds, color=color, lw=2., zorder=3)
    axis.scatter(entry["mean"], y, color=color, marker=symbol, s=46, zorder=4)


def style(axis):
    axis.grid(axis="x", color=GRID, lw=.8)
    axis.axvline(0., color=SECONDARY, lw=1.0, alpha=.72)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(length=0, pad=7, labelcolor=INK)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))


def draw(report):
    eligible = report["analysis"]
    if report["held_role_opened"] or report["individual_scores_exported"] or not eligible["development_only"]:
        raise ValueError("Expected only the authenticated development aggregate")
    primary = eligible["primary_high"]
    readout = eligible["dose_results"]["high"]["paths"]
    n = sum(eligible["capacity"]["admitted_by_width"]["high"].values())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.3, 5.25))
        fig.subplots_adjust(left=.16, right=.97, top=.73, bottom=.235, wspace=.56)
        fig.text(.16, .925, "Where does the frozen reader distinguish donor writes?", fontsize=20, weight="bold")
        fig.text(.16, .866, f"Natural Questions · {n} admitted development articles · same reader and matched larger dose",
                 color=SECONDARY)
        left.set_title("A   Residual minus adapter", loc="left", weight="bold", pad=13)
        left.axvspan(-.01, .01, color="#f3f6f9")
        for i, (_, key, tint) in enumerate(PRIMARY):
            marker(left, i, primary[key], "paired_simultaneous_ci95", tint, "s" if key == "predicted" else "o")
        left.set_yticks(range(len(PRIMARY)), [label for label, _, _ in PRIMARY])
        left.invert_yaxis()
        left.set_xlabel("Odd evidence specificity difference")
        style(left)
        right.set_title("B   Evidence and editorial transport", loc="left", weight="bold", pad=13)
        titles = ("Residual witness", "Residual editorial", "Adapter witness", "Adapter editorial")
        for j, (origin, bank) in enumerate((("X", "W"), ("X", "C"), ("U", "W"), ("U", "C"))):
            marker(right, j-.11, readout["native"][origin]["odd"][bank], "paired_pointwise_ci95", NAVY)
            marker(right, j+.11, readout["predicted"][origin]["odd"][bank], "paired_pointwise_ci95", SIENNA, "s")
        right.set_yticks(range(4), titles)
        right.invert_yaxis()
        right.set_xlabel("Odd transport in the same reader")
        style(right)

        fig.text(.16, .119, "Blue circles   Native BF16        Orange squares   FP32 local prediction",
                 color=SECONDARY, fontsize=9.5)
        fig.text(.16, .069, "Nats per supplied answer token. Panel A uses simultaneous 95% intervals. Panel B uses pointwise 95% intervals.",
                 color=SECONDARY, fontsize=9.5)
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("safe_grade", type=Path)
    cli.add_argument("output_prefix", type=Path)
    args = cli.parse_args()
    with args.safe_grade.open() as stream:
        grade = json.load(stream)
    fig = draw(grade)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=180, metadata={"Software": "KAM research"})
    fig.savefig(args.output_prefix.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": None})


if __name__ == "__main__":
    main()
