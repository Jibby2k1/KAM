"""Plot paired gains over the matched dot-memory control."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(summary, destination):
    labels = ["Rust · 192", "Rust · 288", "Go · 192", "Go · 288"]
    rows = [summary["results"][source]["all"][width]["contrasts"]["dot"]
            for source in ("rust", "go") for width in ("192", "288")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), sharey=True, layout="constrained")
    panels = (("likelihood", "Intact next-token loss", "NLL gain (nats/token)", 1),
              ("geometric_read", "Added geometric read", "NLL gain (nats/token)", 1),
              ("eligible_recovery", "Correct-token retrieval", "Recovery gain (percentage points)", 100))
    y = np.arange(len(rows))
    for axis, (key, title, unit, scale) in zip(axes, panels, strict=True):
        points = np.array([r[key]["mean"] for r in rows]) * scale
        limits = np.array([r[key]["source_seed_ci"] for r in rows]) * scale
        axis.axvline(0, color="#999b9e", linestyle="--", linewidth=1)
        axis.hlines(y, *limits.T, color="#23797b", linewidth=2)
        axis.scatter(points, y, color="#155b5e", zorder=3)
        axis.set_yticks(y, labels)
        axis.set_title(title)
        axis.set_xlabel(unit)
        axis.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Address supervision on held Rust and Go documentation", fontsize=16)
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
