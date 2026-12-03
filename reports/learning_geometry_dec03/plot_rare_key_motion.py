"""Plot the aggregate effects of clipping and a fixed rare-group mass."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "scripts" / "replay_inputs"
TEXT = "#163149"
COLORS = ("#c76346", "#2b587f", "#147468")


def read(name):
    return json.loads((REPLAY / name / "assessment.safe.json").read_text())


def draw():
    clip, group = read("rare_key_clipping"), read("rare_group_mass_mechanism")
    original, clipped = clip["physical_mean"][0]
    original_match, held = group["physical_mean"][0]
    assert np.allclose(original[:3], original_match[:3], rtol=0, atol=1e-12)
    sizes = np.asarray([row[:2] for row in (original, clipped, held)])
    tails = np.asarray([clip["analysis"]["upper_tail"][arm]["top_five_odd_norm_share"]
                        for arm in clip["arms"]] + [
        group["analysis"]["upper_tail"][group["arms"][1]]["top_five_share"]])

    fig, (norm, share) = plt.subplots(1, 2, figsize=(11.9, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("#f8fbfd")
    fig.suptitle("Rare keys account for the large fitted-dose responses", x=.08, y=.97,
                 ha="left", color=TEXT, fontsize=17, weight="bold")
    for ax in (norm, share):
        ax.set_facecolor("#f8fbfd")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8397a5")
        ax.tick_params(axis="both", colors=TEXT, labelsize=9, length=0)
        ax.grid(axis="y", color="#dce6ed", zorder=0)

    labels = ("Original score", "Clipped score", "Rare mass held")
    for index, (color, label) in enumerate(zip(COLORS, labels, strict=True)):
        bars = norm.bar(np.arange(2) + .23 * (index-1), sizes[index], .22,
                        color=color, label=label, zorder=2)
        norm.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color=TEXT)
    norm.set_xticks(range(2), ("Odd response", "Even response"))
    norm.set_ylabel("Mean centered-logit slope", color=TEXT)
    norm.set_ylim(0, 1.65)
    norm.set_title("Terminal motion", loc="left", color=TEXT, fontsize=12, weight="bold")
    bars = share.bar(range(3), tails, color=COLORS, width=.6, zorder=2)
    share.bar_label(bars, labels=[f"{100*value:.1f}%" for value in tails], padding=5, fontsize=9, color=TEXT)
    share.set_xticks(range(3), labels)
    share.yaxis.set_major_formatter(PercentFormatter(1))
    share.set_ylim(0, .5)
    share.set_title("Odd motion in the five largest views", loc="left",
                    color=TEXT, fontsize=12, weight="bold")
    norm.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=8)
    fig.text(.08, .045, "128 WikiText articles × six fixed byte-level checkpoints. Both edits retain stock memory membership.",
             color=TEXT, fontsize=9)
    fig.subplots_adjust(left=.08, right=.97, top=.76, bottom=.18, wspace=.28)
    fig.savefig(ROOT / "docs/demo/media/rare-key-motion.png", dpi=240,
                facecolor=fig.get_facecolor())
    fig.savefig(ROOT / "reports/learning_geometry_dec03/rare-key-motion.pdf",
                facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw()
