"""Plot held pair acceptance and the controlled read."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.65), layout="constrained")
    colors = {"edit": "#8B9BB0", "logistic": "#CB6745", "silu": "#6958AA", "typed": "#147B73"}
    kinds = ["change", "exact", "format", "alternate"]
    x = np.arange(len(kinds))
    for i, (name, label) in enumerate([
        ("edit", "Edit"), ("logistic", "Logistic"), ("silu", "SiLU"), ("typed", "Typed")
    ]):
        values = [100 * data["test_pairs"][name][k] / data["splits"]["test"]["panels"][k] for k in kinds]
        left.bar(x + (i - 1.5) * 0.19, values, 0.18, color=colors[name], label=label)
    left.scatter([0], [1], c="#1B232A", marker="_", s=120, zorder=5)
    left.plot([0.55, 3.42], [80, 80], lw=1.0, ls=":", color="#1B232A")
    left.set_xticks(x, ["Changed value\n(should split)", "Exact copy", "Format edit", "Alternate\nwording"])
    left.set(ylabel="Pairs grouped (%)", ylim=(0, 108), title="The text gate also grouped real changes")
    left.legend(loc="upper center", bbox_to_anchor=(0.55, -0.17), ncols=4, frameon=False, fontsize=9)

    treatments = ["clean", "exact", "format", "alternate"]
    for name, label, color, dash in [
        ("typed", "Typed", colors["typed"], "-"),
        ("silu", "SiLU", colors["silu"], "-"),
        ("origin", "Origin only", colors["logistic"], "--"),
        ("flat", "No grouping", "#526375", "--"),
    ]:
        values = [data["read"][name][k]["nll"] for k in treatments]
        right.plot(x, values, dash, color=color, marker="o", lw=2, label=label)
    right.set_xticks(x, ["No copy", "Exact copy", "Format edit", "Alternate\nwording"])
    right.set(ylabel="New-value loss (nats)", ylim=(0.47, 1.02),
              title="A stale copy changes the normalized read")
    right.legend(loc="upper center", bbox_to_anchor=(0.55, -0.17), ncols=4, frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(args.figure, dpi=185, facecolor="white")


if __name__ == "__main__":
    main()
