"""Plot the paired WikiSQL attention-edge development contrasts."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STUDY = "kam-wikisql-evidence-edge-bundle-v1"
PANELS = ("flash_removal", "protected_restoration")
TITLES = ("Full Flash · loss on removal", "Protected attention · gain on restoration")
CONTRASTS = (("beyond_sham", "Against rotated edit"), ("from_stock", "Against unchanged reader"),
             ("beyond_background", "Against background edit"))
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"
PRIMARY = "#8556a0"


def panel_rows(receipt, direction):
    for index, (suffix, label) in enumerate(CONTRASTS):
        metric = "loss" if direction == "flash_removal" else "gain"
        result = receipt["contrasts"][f"{direction}_{metric}_{suffix}"]["factual_and_changed"]
        interval = result["simultaneous_95_interval" if index == 0 else "paired_95_interval"]
        yield label, result["mean"], *interval


def render(receipt, output):
    if (receipt["study"] != STUDY or receipt["paired_components"] != 48 or len(receipt["seeds"]) != 3
            or not receipt["audit"]["native_stock_margins_exact_all_cases"]):
        raise ValueError("unexpected native attention-edge receipt")
    gate = receipt["bootstrap"]["held_target_logits"]
    all_rows = [list(panel_rows(receipt, direction)) for direction in PANELS]
    extent = [0, gate] + [point for rows in all_rows for _, _, low, high in rows for point in (low, high)]
    span = max(extent) - min(extent)
    xlim = min(extent) - .055 * span, max(extent) + .055 * span
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True, facecolor="white")
        fig.subplots_adjust(left=.324, right=.959, bottom=.242, top=.737, hspace=.58)
        fig.text(.068, .947, "What happens when direct table reads are edited?", fontsize=17,
                 color=INK, fontweight="bold", va="top")
        fig.text(.068, .875, "48 WikiSQL development questions · 3 fixed fits · both option orders", fontsize=10.2,
                 color=MUTED, va="top")
        for ax, title, rows in zip(axes, TITLES, all_rows, strict=True):
            ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold", pad=6)
            for index, (_, value, low, high) in enumerate(rows):
                color = PRIMARY if index == 0 else "#677686"
                ax.hlines(index, low, high, linewidth=2, color=color)
                ax.scatter(value, index, marker="D" if index == 0 else "o", color=color, s=29, zorder=3)
            ax.axvline(0, linewidth=.9, color="#7c858e", zorder=0)
            ax.axvline(gate, linewidth=.9, color=PRIMARY, linestyle="--", alpha=.65, zorder=0)
            ax.set_yticks(range(3), [label for label, *_ in rows])
            ax.set(xlim=xlim, ylim=(2.45, -.45))
            ax.grid(axis="x", color=GRID, linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=5, labelsize=9)
        axes[-1].set_xlabel("Difference in gold-answer margin (logits)", color=INK, labelpad=9)
        fig.text(.068, .09, f"The dashed line marks the +{gate:.2f}-logit advance criterion for the rotated-edit contrast.",
                 fontsize=8.9, color=MUTED)
        fig.text(.068, .048, "Question-resampled 95% intervals. Purple contrasts use simultaneous intervals.",
                 fontsize=8.9, color=MUTED)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("edge-bundle.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[4] / "docs/demo/media/wikisql-edge-bundle")
    args = parser.parse_args()
    render(json.loads(args.source.read_text()), args.output)


if __name__ == "__main__":
    main()
