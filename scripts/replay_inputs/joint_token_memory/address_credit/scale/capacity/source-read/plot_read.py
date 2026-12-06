"""Draw the cross-source read difference before and after standardization."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PAIRS = (("rust", "192"), ("rust", "288"), ("go", "192"), ("go", "288"))


def series(axis, data, y, color, label):
    means = [r["mean"] for r in data]
    lower, upper = np.asarray([r["ci"] for r in data]).T
    axis.hlines(y, lower, upper, color=color, linewidth=1.7)
    axis.scatter(means, y, color=color, s=25, zorder=3, label=label)


def plot(data, output):
    samples = [data["panels"][w]["sources"][role] for role, w in PAIRS]
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True, layout="constrained")
    y = np.arange(len(samples))
    for axis in axes:
        axis.axvline(0, color="#999b9e", linestyle="--", linewidth=1)
        axis.set_yticks(y, [f"{role.title()} · {w}" for role, w in PAIRS])
        axis.set_xlabel("Difference vs FineWeb-Edu (nats/token)")
        axis.grid(axis="x", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    series(axes[0], [s["raw_vs_native"]["read_gain_vs_dot"] for s in samples],
           y - .12, "#b05a32", "Original source mix")
    series(axes[0], [s["standardized_vs_native"]["read_gain_vs_dot"] for s in samples],
           y + .12, "#166e74", "Common source mix")
    series(axes[1], [s["standardized_vs_native"]["gate_contribution"] for s in samples],
           y - .12, "#786183", "Gate weight")
    series(axes[1], [s["standardized_vs_native"]["ratio_contribution"] for s in samples],
           y + .12, "#2f7b54", "Branch probability ratio")
    axes[0].set_title("Read gain over matched dot")
    axes[1].set_title("Contributions on the common mix")
    axes[0].invert_yaxis()
    for axis in axes:
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.19), frameon=False,
                    ncols=2, fontsize=9)
    figure.suptitle("Why does the geometric read help more on technical text?", fontsize=15)
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
