"""Draw the public two-layout menu intervention result."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


def draw(output):
    receipt = Path(__file__).parent / "receipts/assessment-grade.safe.json"
    data = json.loads(receipt.read_text())
    assert data["classification"] == "menu-following" and data["families"] == 128
    point = data["descriptive_paired_estimates"]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.13, right=.92, top=.78, bottom=.22)
    ax.set_facecolor("#f8fafd")
    styles = (("early", "Menu in earlier band", "#195eaa", "o"),
              ("late", "Menu in later band", "#a05423", "s"))
    for layout, label, color, marker in styles:
        rows = [point[f"M:{layout}:{position}-active"] for position in ("early", "late")]
        means = [row["mean_logits"] for row in rows]
        errors = [[row["mean_logits"] - row["descriptive_paired_95_logits"][0] for row in rows],
                  [row["descriptive_paired_95_logits"][1] - row["mean_logits"] for row in rows]]
        ax.errorbar([0, 1], means, yerr=errors, color=color, marker=marker, linewidth=2.6,
                    markersize=7, capsize=4, label=label)
        for position, mean in enumerate(means):
            dy = 11 if mean > 1 else -17
            dx = -12 if position == 0 else 12
            ax.annotate(f"{mean:.2f}", (position, mean), xytext=(dx, dy),
                        textcoords="offset points", color=color, weight="bold", ha="center")
    ax.set_xticks([0, 1], ["Write earlier band", "Write later band"])
    ax.set_xlim(-.28, 1.28)
    ax.set_ylim(-1.15, 10.65)
    ax.set_ylabel("Shift toward donor (logits)")
    ax.grid(axis="y", color="#dce5f3")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd7e7")
    ax.tick_params(length=0, labelcolor="#273c5a")
    ax.legend(loc="upper center", frameon=False, fontsize=9.5, ncol=2)
    fig.text(.075, .92, "The larger write effect follows the menu", fontsize=18,
             color="#182944", weight="bold")
    fig.text(.075, .039, "128 fresh families. Error bars are descriptive paired 95% intervals.",
             fontsize=9.5, color="#344765")
    fig.savefig(output, dpi=220)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
