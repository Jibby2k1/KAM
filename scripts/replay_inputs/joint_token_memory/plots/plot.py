"""Plot source transfer and the measured geometry of jointly trained heads."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS = {
    "wider_lexical": ("Wide lexical", "#64748b"),
    "dot": ("Dot", "#176d74"),
    "silu": ("SiLU", "#8053a1"),
    "product": ("Product", "#a95b21"),
    "short": ("Dense 256", "#b34d60"),
    "wide": ("Dense 1023", "#1b365d"),
}


def read(path):
    return json.loads(path.read_text())


def line_with_seeds(ax, records, measure, name, color):
    steps = sorted(map(int, records[0]["ages"]))
    values = np.array([[measure(record["ages"][str(step)]) for step in steps] for record in records])
    ax.plot(steps, values.T, color=color, alpha=.24, linewidth=1)
    ax.plot(steps, values.mean(axis=0), color=color, label=name, linewidth=2.5, marker="o", markersize=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("transfer", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    panels = read(args.transfer)["panels"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), layout="constrained")
    ax = axes[0, 0]
    for i, (role, panel) in enumerate(sorted(panels.items())):
        for j, (arm, (name, color)) in enumerate(ARMS.items()):
            value = panel["arms"][arm]["nll"] - panel["arms"]["dot"]["nll"]
            ax.scatter(value, i * 7 + j, color=color, s=34)
            if arm != "dot":
                low, high = panel["comparison"][arm]["nll"]["ci"]
                ax.hlines(i * 7 + j, low, high, color=color, linewidth=1.6)
    ax.set_yticks([i * 7 + j for i in range(len(panels)) for j in range(6)],
                  [f"{role} · {name}" for role in sorted(panels) for name, _ in ARMS.values()])
    ax.axvline(0, color="#64748b", linewidth=1, linestyle="--")
    ax.invert_yaxis()
    ax.set(title="Fresh source transfer", xlabel="Loss above dot (nats/token)")
    probes = (
        (axes[0, 1], "True-token shortlist coverage", "Share of target positions", lambda row: row["coverage"]),
        (axes[1, 0], "Query geometry relative to initialization", "Centered kernel alignment", lambda row: row["geometry"]["query"]["cka_init"]),
        (axes[1, 1], "Correct versus incorrect distant keys", "Mean same-record cosine margin", lambda row: row["fixed_record_margin"]["far/cosine"]["mean"]),
    )
    for ax, title, ylabel, metric in probes:
        for arm, (name, color) in ARMS.items():
            files = sorted(args.geometry.glob(f"*-{arm}.json"))
            if not files:
                continue
            assert len(files) == 3
            line_with_seeds(ax, [read(file) for file in files], metric, name, color)
        ax.set(title=title, ylabel=ylabel, xlabel="Optimizer step")
    axes[0, 1].legend(loc="best", frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("Joint pretraining with causal token memory", fontsize=19, fontweight="bold")
    fig.savefig(args.out, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
