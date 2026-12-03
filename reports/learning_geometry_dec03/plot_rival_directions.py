"""Draw the fit-only IM-TQA rival-direction diagnostic from its sealed aggregate."""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "scripts/replay_inputs/imtqa_fit_directions/receipts/fit-direction.safe.json"
ARMS = (("Row rival", "row-rival-only"), ("Column rival", "column-rival-only"), ("Mixed", "mixed"))


def midpoint(interval):
    return (interval[0] + interval[1]) / 2


def draw(output):
    arms = json.loads(RECEIPT.read_bytes())["diagnostic"]["anchored"]["arms"]
    ink, muted, background = "#172334", "#52647a", "#fbfcfe"
    initial, saved = "#206e86", "#a94b36"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.3), facecolor=background,
                                      gridspec_kw={"width_ratios": (1.34, 1)})
    fig.subplots_adjust(left=.18, right=.96, top=.69, bottom=.25, wspace=.34)
    fig.text(.063, .91, "How much does swapping the training rival rotate the fit?", fontsize=20, weight="bold")
    fig.text(.063, .842, "124 original IM-TQA fit gadgets in one common score chart", fontsize=11.5, color=muted)
    fig.text(.063, .05, "The left panel shows one projected coordinate. The angles on the right use the full 64-dimensional vectors.",
             color=muted, fontsize=9.5)
    for axis in (left, right):
        axis.set_facecolor(background)
        axis.xaxis.grid(True, color="#dce4ed", lw=.8)
        axis.set_ylim(2.5, -.5)
        axis.tick_params(axis="both", length=0, pad=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    left.axvline(0, color="#73869b", lw=1.1)
    left.set(yticks=range(3), yticklabels=[label for label, _ in ARMS], xlim=(-11, 11),
             xlabel="Projection on the rival-specific axis (%)")
    right.set(yticks=range(3), yticklabels=[], xlim=(0, 1.68),
              xlabel="Angle from initial descent to fit (degrees)")
    for index, (_, arm_name) in enumerate(ARMS):
        arm = arms[arm_name]
        before = 100 * midpoint(arm["initial_descent_components"]["signed_specialist_fraction"])
        after = 100 * midpoint(arm["saved_fit_components"]["signed_specialist_fraction"])
        left.scatter(before, index - .11, color=initial, s=58, zorder=3)
        left.scatter(after, index + .11, marker="D", color=saved, s=41, zorder=3)
        angle = math.degrees(math.acos(midpoint(arm["initial_descent_cosine_to_saved_fit"])))
        right.barh(index, angle, height=.27, color="#bacfdd", zorder=2)
        right.text(angle + .044, index, f"{angle:.2f}°", va="center", fontsize=10)
    handles = [Line2D([], [], marker="o", ls="", color=initial, label="Initial descent"),
               Line2D([], [], marker="D", ls="", color=saved, label="Saved fit")]
    left.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.23), frameon=False, ncols=2,
                fontsize=9)
    fig.savefig(output, dpi=180, facecolor=background)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
