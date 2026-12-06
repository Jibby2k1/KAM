"""Plot differences between objectives in inventory-centered score space."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(results, out):
    panels = results["panels"]
    cases = ("wiki-0", "wiki-1", "crec-0", "crec-1")
    labels = ("WikiText · native", "WikiText · shifted", "Senate · native", "Senate · shifted")
    fig, (loss, angles) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained",
                                     gridspec_kw={"width_ratios": (1.6, 1)})
    for y, name in enumerate(cases):
        panel = panels[name]
        for j, (objective, color) in enumerate((("authentic", "#9d4d39"), ("utility", "#1b6b7c"))):
            v = panel["methods"][f"{objective}_source"]["protected"]
            m, (lo, hi) = v["mean"], v["ci"]
            loss.errorbar(m, y + .12 * (2 * j - 1), xerr=[[m - lo], [hi - m]],
                          fmt="o", capsize=3, color=color,
                          label=("Authenticity objective", "Next-byte objective")[j] if y == 0 else None)
        for j, (mode, color, marker) in enumerate((("query", "#694e89", "o"), ("source", "#1b6b7c", "D"))):
            cos = [v["feature_cosine"] for k, v in panel["geometry"].items() if k.endswith(f"/{mode}")]
            angles.scatter(cos, y + .12 * (2 * j - 1) + np.array((-.04, 0, .04)), color=color,
                           marker=marker, s=26, label=f"{mode.title()} head" if y == 0 else None)
    loss.set(title="Outcome of changing the training objective", xlabel="Protected next-byte loss saved (nats/byte)")
    angles.set(title="Angle between the learned score directions", xlabel="Cosine in centered score space", xlim=(-1.05, 1.05))
    for axis in (loss, angles):
        axis.set_yticks(range(4), labels if axis is loss else [""] * 4)
        axis.set_ylim(4.2, -.5)
        axis.axvline(0, color="#717b84", lw=.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=.18)
        axis.legend(loc="lower center", frameon=False, fontsize=8)
    fig.savefig(out, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    plot(json.loads(a.data.read_text()), a.output)
