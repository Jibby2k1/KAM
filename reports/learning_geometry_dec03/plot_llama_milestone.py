"""Render the two-panel milestone PDF from the three public analysis receipts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


def read_json(path):
    return json.loads(path.read_text())


def panel_heading(ax, title, details):
    ax.text(0, 1.16, title, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom")
    ax.text(0, 1.05, details, transform=ax.transAxes, fontsize=8,
            color="#495965", va="bottom")


def plot(receipt_directory, output):
    sharper = receipt_directory / "trained_bank_stability" / "sharper"
    transport = read_json(sharper / "assessment.safe.json")
    outward = read_json(sharper / "outward" / "assessment.safe.json")
    held = read_json(receipt_directory / "held_fit" / "assessment.safe.json")
    if transport["query_radius_fractions"] != outward["query_radius_fractions"]:
        raise ValueError("the robustness receipts use different query radii")
    if transport["aggregate"]["n"] != outward["banks"]:
        raise ValueError("the robustness receipts use different bank counts")

    radii_pct = [100 * radius for radius in outward["query_radius_fractions"]]
    count = outward["banks"]
    transported_column = transport["gap_columns"].index("sharp_remaining_gap")
    fp64_counts = [row[transported_column] for row in transport["aggregate"]["counts_over_0"]]
    outward_counts = [row["positive"] for row in outward["aggregate"]]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "text.color": "#142b36",
        "axes.labelcolor": "#142b36",
        "axes.edgecolor": "#687b86",
        "axes.linewidth": 0.65,
        "xtick.color": "#334850",
        "ytick.color": "#334850",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 2.77))
    fig.subplots_adjust(left=0.089, right=0.975, top=0.79, bottom=0.237, wspace=0.41)
    blue, copper = "#1a6d8a", "#9f4b24"

    panel_heading(a, "A  Rounded-bank write separation", f"{count} generated-input Llama head banks")
    a.plot(radii_pct, outward_counts, color=blue, linewidth=1.55, marker="D",
           markersize=6.7, markerfacecolor="white", markeredgewidth=1.05,
           label="Direct bound (outward)", zorder=3)
    a.plot(radii_pct, fp64_counts, color=copper, linestyle="--", linewidth=1.3,
           marker="o", markersize=3.1, markeredgewidth=0.7,
           label="Sharp transport (FP64)", zorder=4)
    a.set_xscale("log")
    a.set_xlim(radii_pct[0] / 1.25, radii_pct[-1] * 1.24)
    a.set_ylim(-0.7, count + 0.75)
    a.set_xticks(radii_pct, [f"{value:g}" for value in radii_pct])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_yticks([0, 4, 8, count])
    a.set_xlabel("Radius (% of stock query norm, log scale)", labelpad=6)
    a.set_ylabel("Banks with positive bound", labelpad=5)
    a.grid(axis="y", color="#e4eaee", linewidth=0.65)
    a.legend(loc="lower left", bbox_to_anchor=(0, -0.414), frameon=False, ncols=2,
             fontsize=7.4, handlelength=1.9, borderpad=0, columnspacing=1.2)

    panel_heading(b, "B  Fitted key-energy residual",
                  f"{held['held_groups']} held MuSiQue questions · paired 97.5% CIs")
    gate = held["practical_nats_per_token"]
    b.axvline(0, color="#788790", linewidth=0.85, zorder=1)
    b.axvline(gate, color=copper, linewidth=1.1, linestyle=(0, (2.4, 2.2)), zorder=1)
    b.text(gate - 0.0003, 1.40, f"Preregistered gate {gate:+.2f}", color=copper,
           ha="right", va="center", fontsize=7.3,
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    for row, control in ((1, "stock"), (0, "affine")):
        contrast = held["key_energy_comparisons"][control]
        mean = contrast["mean"]
        low, high = contrast["paired_interval"]
        b.errorbar(mean, row, xerr=[[mean - low], [high - mean]], fmt="o",
                   color=blue, markersize=4.3, elinewidth=1.35, capsize=3,
                   capthick=1.15, zorder=3)

    b.set_xlim(-0.0089, 0.012)
    b.set_ylim(-0.48, 1.62)
    b.set_xticks([-0.008, -0.004, 0, 0.004, 0.008],
                 ["−0.008", "−0.004", "0", "+0.004", "+0.008"])
    b.set_yticks([1, 0], ["vs. stock", "vs. affine"])
    b.tick_params(axis="y", length=0, pad=5)
    b.set_xlabel("Held NLL gain (nats/token, positive is better)", labelpad=6)
    b.spines["left"].set_visible(False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(output, metadata={"Title": "Rounded write separation and held NLL gains",
                                  "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_directory", type=Path,
                        help="path to scripts/replay_inputs/llama_score_geometry_commission")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.receipt_directory, args.output)
