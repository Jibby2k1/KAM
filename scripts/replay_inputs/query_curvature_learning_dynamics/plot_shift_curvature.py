"""Plot the exact SiLU sign boundary and archived head compression."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from diagnose_shift_curvature import STUDY, even


INK = "#273745"
BLUE = "#235b84"
DARK_RED = "#883c41"
PALETTE = LinearSegmentedColormap.from_list("signed curvature", ["#923e49", "#faf8f1", "#276e91"])


def draw(receipt, target):
    if receipt["study"] != STUDY or receipt["checked_checkpoint_count"] != 168:
        raise ValueError("unexpected diagnostic source")
    x = np.linspace(0, 8., 321)
    y = np.linspace(.05, 3.3, 181)
    shift, dose = np.meshgrid(x, y)
    normalized = (even(shift + 2 * dose, "silu") - 2 * even(shift, "silu") +
                  even(shift - 2 * dose, "silu")) / (4 * dose**2)
    ages = np.asarray(receipt["ages"])
    trace = receipt["mean_across_seeds"]["silu"]
    fits = [trace[str(age)]["registered_fit"] for age in ages]
    samples = [trace[str(age)]["fresh_shift_0.84"] for age in ages]
    unit = [row["unit_mean_normalized_contrast"] for row in fits]
    fresh = [row["unit_mean_normalized_contrast"] for row in samples]
    head = [row["head_contrast_rms"] / row["same_weight_quadratic_contrast_rms"] for row in fits[1:]]

    with plt.rc_context({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "text.color": INK,
                         "axes.edgecolor": "#96a3aa", "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": (1.12, 1)})
        fig.subplots_adjust(left=.085, right=.974, bottom=.165, top=.75, wspace=.34)
        fig.text(.085, .935, "SiLU changes how strongly the two factors interact", fontsize=18, weight="bold")
        fig.text(.085, .865, "Analytic sign boundary and six fixed generated training trajectories", fontsize=10.3)
        left.set_title("Single unit with equal factor offsets", loc="left", fontsize=11.4, weight="bold", pad=12)
        heat = left.pcolormesh(x, y, normalized, cmap=PALETTE, shading="auto", rasterized=True,
                               norm=TwoSlopeNorm(vmin=-.08, vcenter=0, vmax=1))
        left.contour(x, y, normalized, levels=[0], colors=[INK], linewidths=1.4)
        left.axvline(receipt["silu_curvature_inflection_abs"], color="#47545d", linestyle="--", linewidth=1.1)
        left.text(.32, 2.79, "Positive finite\ncontrast", color=BLUE, weight="bold", fontsize=9)
        left.text(5.78, 2.37, "Negative\nfinite contrast", color=DARK_RED, weight="bold", fontsize=9)
        left.annotate("Pointwise inflection", xy=(receipt["silu_curvature_inflection_abs"], .27),
                      xytext=(3.25, .48), color=INK, fontsize=8,
                      arrowprops={"arrowstyle": "-", "color": "#67767e", "linewidth": .8})
        left.set(xlabel=r"Absolute nuisance shift $|z|$", ylabel=r"Factor offset $p=q$", xlim=(0, 8), ylim=(.05, 3.3))
        bar = fig.colorbar(heat, ax=left, pad=.035, shrink=.98, ticks=(-.075, 0, .5, 1))
        bar.ax.tick_params(labelsize=8)
        bar.set_label(r"Normalized contrast $C/(pq)$", fontsize=8.5)

        right.set_title("Learned contrast relative to a quadratic", loc="left", fontsize=11.4, weight="bold", pad=12)
        right.axhline(1, color="#a6b0ad", linewidth=.85)
        right.plot(ages, unit, color=BLUE, marker="o", markersize=3.2, linewidth=2, label="Mean unit on fitting probes")
        right.plot(ages, fresh, color="#699d9e", marker="o", markersize=3, linewidth=1.7,
                   label="Mean unit on fresh probes, noise 0.84")
        right.plot(ages[1:], head, color=DARK_RED, marker="s", markersize=3, linewidth=1.7,
                   label="Head contrast RMS, same weights")
        right.set_xscale("symlog", linthresh=1, linscale=.8, base=2)
        right.set_xticks([0, 1, 4, 16, 64, 256], ["0", "1", "4", "16", "64", "256"])
        right.set(xlim=(0, 294), ylim=(.29, 1.04), xlabel="Training updates", ylabel="Fraction of quadratic reference")
        right.grid(axis="y", color="#dde4e7", linewidth=.65)
        right.legend(frameon=False, loc="lower left", fontsize=8.6, handlelength=2.1, labelspacing=.44)
        fig.savefig(target.with_suffix(".png"), dpi=180, facecolor="white", metadata={"Software": "KAM diagnostic"})
        fig.savefig(target.with_suffix(".pdf"), dpi=180, facecolor="white",
                    metadata={"Creator": "KAM diagnostic", "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=here.with_name("shift-curvature.safe.json"))
    parser.add_argument("--output", type=Path, default=here.parents[3] / "docs/demo/media/query-shift-curvature")
    args = parser.parse_args()
    draw(json.loads(args.receipt.read_bytes()), args.output)
