"""Plot the registered E663 aggregate dose response and weighted midpoint."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

DOSES = (0, 0.25, 0.5, 0.75, 1)
DOSE_NAMES = ("1/4", "1/2", "3/4", "1")


def series(estimates, symbol):
    rows = [estimates[f"{symbol}({dose})"] for dose in DOSE_NAMES]
    means = [0] + [row["mean_logits"] for row in rows]
    errors = [
        [0] + [abs(row["descriptive_paired_95_logits"][side] - row["mean_logits"]) for row in rows]
        for side in range(2)
    ]
    return means, errors


def plot(estimates, output):
    menu, menu_errors = series(estimates, "A")
    neutral, neutral_errors = series(estimates, "N")
    weighted = estimates["B"]["mean_logits"]
    deficit = estimates["J"]["mean_logits"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": "#15263d", "axes.labelcolor": "#15263d",
        "xtick.color": "#34495e", "ytick.color": "#34495e",
    })
    figure, axes = plt.subplots(figsize=(10.3, 5.6), dpi=160)
    figure.patch.set_facecolor("#f7fafc")
    axes.set_facecolor("#ffffff")
    axes.plot([0, 1], [0, menu[-1]], "--", lw=1.85, color="#7b8ca5",
              label="Affine line through stock and full write")
    axes.errorbar(DOSES, menu, yerr=menu_errors, marker="o", capsize=4, color="#087e78",
                  lw=2, ms=6, label="Menu band")
    axes.errorbar(DOSES, neutral, yerr=neutral_errors, marker="o", capsize=3, color="#74839a",
                  lw=1.4, ms=5, label="Neutral band")
    axes.plot([0.5], [weighted], marker="D", mec="#9d521d", mfc="white", mew=1.5, ms=10,
              ls="none", label="Exact weighted midpoint")
    axes.annotate("", xy=(0.5, menu[-1] / 2), xytext=(0.5, weighted + 0.11),
                  arrowprops={"arrowstyle": "<->", "color": "#9d521d", "lw": 1.3})
    axes.text(0.476, (menu[-1] / 2 + weighted) / 2,
              f"Midpoint deficit\n{deficit:.3f} logits", ha="right", va="center",
              color="#7e3e19", fontsize=10)
    axes.set_xlim(-0.025, 1.035)
    axes.set_ylim(-0.42, 9.85)
    axes.set_xlabel("Fraction of donor displacement", labelpad=11)
    axes.set_ylabel("Shift toward donor (logits)", labelpad=14)
    axes.set_xticks(DOSES, ("Stock", "¼", "½", "¾", "Full"))
    axes.yaxis.set_major_locator(MultipleLocator(2))
    axes.grid(axis="y", lw=0.7, color="#dde6ef")
    axes.set_axisbelow(True)
    axes.tick_params(length=0, pad=8)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor="#223a52")
    figure.text(0.108, 0.954, "A fixed Llama donor write has a nonlinear dose response",
                fontsize=17, fontweight="bold")
    figure.text(0.108, 0.906, "128 fresh generated families · fixed block-16 band and two-code readout",
                fontsize=10, color="#3e536f")
    figure.subplots_adjust(left=0.108, right=0.977, bottom=0.143, top=0.86)
    figure.savefig(output, facecolor=figure.get_facecolor(),
                   metadata={"Description": "E663 exact grade receipt and paired descriptive intervals."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args()
    receipt = Path(__file__).with_name("receipts") / "assessment-grade.safe.json"
    grade = json.loads(receipt.read_bytes())
    if grade["families"] != 128 or grade["status"] != "assessment-graded":
        raise SystemExit("Expected the complete 128-family E663 assessment")
    plot(grade["descriptive_paired_estimates"], cli.output)
