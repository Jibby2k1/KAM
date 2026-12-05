"""Plot the checked native combined writes and head-context changes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


INK = "#182e43"
GRAY = "#596a7a"
TEAL = "#007b88"
ORANGE = "#c45128"


def render(record, output):
    population = record["cohorts"]["unlinked"]
    display = record["display"]
    age0, age1 = str(record["ages"][0]), str(record["ages"][-1])
    fit = population["fits"][str(display["seed"])]
    xy = display["overview_edges"]
    layers = record["layers"]
    arms = record["arms"]
    charts = [[np.asarray(fit["arms"][arm][age]["overview_density_min_five"], dtype=float).T
               for age in (age0, age1)] for arm in arms]
    shown = [panel[np.isfinite(panel)] for row in charts for panel in row]
    high = max((count.max() for count in shown if count.size), default=5)

    figure, panel = plt.subplots(2, 3, figsize=(12, 8.1))
    figure.subplots_adjust(left=.088, right=.96, top=.83, bottom=.15, hspace=.51, wspace=.48)
    figure.text(.07, .965, "How Llama’s executed writes change during training",
                va="top", fontsize=18, weight="bold", color=INK)
    figure.text(.07, .919, f"{population['families']} held unlinked 2Wiki families, with two answer orders.",
                va="top", fontsize=10, color=GRAY)

    for a, (arm, name) in enumerate(zip(arms, ("Linear", "SiLU"), strict=True)):
        for t, age in enumerate((age0, age1)):
            ax = panel[a, t]
            image = ax.imshow(charts[a][t], origin="lower", extent=[xy[0], xy[-1], xy[0], xy[-1]],
                              vmin=0, vmax=high, cmap="PuBu", interpolation="nearest")
            ax.axhline(0, color="#8796a5", lw=.6)
            ax.axvline(0, color="#8796a5", lw=.6)
            trajectory = [fit["arms"][arm][str(step)]["projected_centroid"]
                          for step in record["ages"] if step <= int(age)]
            path = np.asarray(trajectory)
            ax.plot(path[:, 0], path[:, 1], color=ORANGE, marker="o", markersize=3, lw=1.3)
            ax.set(title=f"Layer {display['layer']} · {name} · update {age}", xlabel="First write coordinate",
                   ylabel="Second write coordinate", xlim=(-5, 5), ylim=(-5, 5),
                   xticks=[-4, 0, 4], yticks=[-4, 0, 4])
    figure.colorbar(image, ax=list(panel[:, :2].flatten()), shrink=.68, fraction=.055, pad=.025, label="Families per bin")

    ax = panel[0, 2]
    ages = record["ages"]
    fits = population["fits"]
    for j, (layer, color) in enumerate(zip(layers, ("#8291a0", "#6f74a8", TEAL, ORANGE), strict=True)):
        values = np.array([[f["matched_arm_linear_cka"][str(age)][j] for age in ages]
                           for f in fits.values()])
        if layer == 31:
            ax.fill_between(ages, values.min(axis=0), values.max(axis=0), color=color, alpha=.14, lw=0)
        ax.plot(ages, values.mean(axis=0), color=color, marker="o", lw=1.8, label=f"Layer {layer}")
    ax.set(title="Do the two arms arrange writes alike?", xlabel="Training updates",
           ylabel="Agreement (linear CKA)", xticks=ages, ylim=(0, 1.04))
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax = panel[1, 2]
    paired = population["paired_silu_minus_linear_64_to_256"]
    change = np.asarray(paired["mean"])
    intervals = np.asarray(paired["pointwise_95"])
    for m, (name, color, shift) in enumerate(zip(("Motion", "Order half-gap"), (TEAL, ORANGE), (-.1, .1), strict=True)):
        positions = np.arange(len(layers)) + shift
        ax.hlines(positions, intervals[:, m, 0], intervals[:, m, 1], color=color, lw=2)
        ax.scatter(change[:, m], positions, color=color, s=24, label=name)
    ax.axvline(0, color=GRAY, lw=.8)
    ax.set(title="Paired change · SiLU minus linear", xlabel="Difference / early distance",
           ylabel="Adapter layer", yticks=np.arange(len(layers)), yticklabels=layers)
    ax.legend(frameon=False, fontsize=8)
    figure.text(.07, .06,
                "Orange traces the mean projected write. Bins with fewer than five families are blank. The band spans the three layer-31 fits.",
                fontsize=9, color=GRAY)
    for extension in ("png", "pdf"):
        figure.savefig(output.with_suffix("." + extension), dpi=170,
                       metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    render(json.loads(args.receipt.read_bytes()), args.figure)
