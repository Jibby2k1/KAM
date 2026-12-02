"""Render the public TimeDial aggregate with matched context conditions."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "grade-v1.safe.json").read_text())["metric_results"]
ABSOLUTE = DATA["equal_fixed_seed_absolute_accuracy"]
PAIRED = DATA["equal_seed_paired_KAM_minus_dot"]


def main():
    fig, (absolute, contrast) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.05, 1]},
                                            layout="constrained")
    fig.patch.set_facecolor("#faf9f6")
    for axis in absolute, contrast:
        axis.set_facecolor("#faf9f6")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(length=0, labelcolor="#243145")
        axis.grid(axis="x", color="#dadde1", linewidth=.6)
        axis.set_axisbelow(True)

    labels = ["Untouched Llama", "KAM adapter", "Dot adapter"]
    colors = ["#515f6e", "#076e69", "#7f4792"]
    for row, (key, color) in enumerate(zip(("untouched", "KAM", "dot"), colors, strict=True)):
        hide, full = [100 * ABSOLUTE[key][condition] for condition in ("hide-native", "full-native")]
        absolute.plot([hide, full], [row, row], color=color, alpha=.55, linewidth=2)
        absolute.scatter([hide], [row], facecolors="#faf9f6", edgecolors=color, linewidths=1.6, s=63)
        absolute.scatter([full], [row], color=color, s=63)
    absolute.set_yticks(range(3), labels)
    absolute.invert_yaxis()
    absolute.set_xlim(58, 72)
    absolute.set_ylim(2.6, -.6)
    absolute.set_xticks([60, 64, 68, 72])
    absolute.set_xlabel("Official two-best accuracy (%)")
    absolute.set_title("Carrier only ○       Full dialogue ●", loc="left", fontsize=11, color="#243145")

    outcomes = (
        ("full-native", "Full dialogue"),
        ("hide-native", "Carrier only"),
        ("visibility-interaction-native", "Gain from dialogue"),
    )
    contrast.axvline(0, color="#707783", linewidth=.8)
    for row, (key, label) in enumerate(outcomes):
        record = PAIRED[key]
        point = 100 * record["paired_accuracy_difference"]
        lower, upper = [100 * value for value in record["paired_95_interval"]]
        contrast.errorbar(point, row, xerr=[[point-lower], [upper-point]], fmt="o",
                          color="#076e69", capsize=3, markersize=5, linewidth=1.5)
    contrast.set_yticks(range(3), [label for _, label in outcomes])
    contrast.set_ylim(2.6, -.6)
    contrast.set_xlim(-4, 8)
    contrast.set_xticks([-4, 0, 4, 8])
    contrast.set_xlabel("KAM minus dot (percentage points)")
    contrast.set_title("Paired 95% component intervals", loc="left", fontsize=11, color="#243145")
    fig.suptitle("TimeDial dialogue challenge", color="#17283d", fontsize=16, fontweight="bold", ha="left", x=.01)
    fig.savefig(ROOT.parents[2] / "docs/demo/media/timedial-results.png", dpi=180, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
