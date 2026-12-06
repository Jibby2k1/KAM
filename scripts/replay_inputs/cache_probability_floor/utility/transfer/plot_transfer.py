"""Plot frozen source and shift transfer relative to the protected baseline."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(result, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), layout="constrained", sharex=True, sharey=True)
    methods = ("utility_source", "utility_query", "authentic_source")
    labels = ("Next-byte training with source", "Next-byte training, query only",
              "Authenticity training with source")
    colors = ("#1b6b7c", "#6b5089", "#9d4d39")
    for axis, role, title in zip(axes, ("book", "fr"), ("Gutenberg books", "Federal Register")):
        for y, offset in enumerate((0, 1, 3)):
            panel = result["panels"][f"{role}-{offset}"]
            for j, (arm, color, name) in enumerate(zip(methods, colors, labels)):
                read = panel["methods"][arm]["protected"]
                m, (lo, hi) = read["mean"], read["ci"]
                axis.errorbar(m, y + .16 * (j - 1), xerr=[[m - lo], [hi - m]],
                              fmt="o", capsize=3, color=color, ms=5,
                              label=name if y == 0 and axis is axes[0] else None)
        axis.set(title=title, yticks=range(3), yticklabels=("Native", "+1 shift", "+3 shift"),
                 xlabel="Protected NLL saved (nats per byte)", ylim=(3.05, -.5))
        axis.axvline(0, color="#77838b", lw=.8)
        axis.grid(axis="x", alpha=.18)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].legend(loc="lower center", frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("plot", type=Path)
    a = p.parse_args()
    plot(json.loads(a.result.read_text()), a.plot)
