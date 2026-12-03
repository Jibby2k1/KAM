"""Plot exact aggregate shortlist robustness counts on the frozen ConditionalQA panel."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

RECEIPT = "78157eda2823c7fdd7807a59efaee10a728a8f63de3c55a0b46a1a33343abd44"
THRESHOLDS = (-16, -14, -12, -10, -8, -6)
LABELS = ["Rank\nonly", *[rf"$2^{{{n}}}$" for n in THRESHOLDS]]


def counts(payload, scale, arm):
    row = payload["scores_by_common_factor"][scale]["arms"][arm]["unconditional"]
    points = [row["counts"]["complete_at_five"]["endpoints"]]
    for γ in THRESHOLDS:
        cell = row["robustness_curve"][f"2^{γ}"]["endpoints"]
        if cell["numerically_unresolved"] or cell["certified_robust"] != cell["possible_robust"]:
            raise ValueError("This plot requires a resolved count at every threshold")
        points.append(cell["certified_robust"])
    return points


def plot(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("Expected original E611 safe receipt")
    payload = json.loads(raw)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "text.color": "#172644", "axes.labelcolor": "#172644",
        "xtick.color": "#40516b", "ytick.color": "#40516b",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": "#c9d4e5", "axes.titleweight": "bold",
        "axes.facecolor": "#f8fafd", "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.7), sharey=True)
    x = tuple(range(len(LABELS)))

    inputs = (
        ("Three scorers at the archived scale", (
            ("zero", "1", "Zero residual", "#667991", ":", "s"),
            ("ordinary", "1", "Ordinary fit", "#a35618", "--", "^"),
            ("directional", "1", "Directional fit", "#1852a0", "-", "o"),
        )),
        ("Same directional scores, rescaled", (
            ("directional", "0.5", "Half logits", "#667991", ":", "s"),
            ("directional", "1", "Archived logits", "#1852a0", "-", "o"),
            ("directional", "2", "Double logits", "#a35618", "--", "^"),
        )),
    )
    for ax, (title, curves) in zip(axes, inputs, strict=True):
        ax.set_title(title, loc="left", pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5f0", linewidth=0.8)
        ax.set_xticks(x, LABELS)
        ax.yaxis.set_major_locator(MultipleLocator(16))
        ax.set_ylim(0, 80)
        ax.axvline(0.5, color="#d0ddec", linewidth=1)
        ax.tick_params(length=0, pad=6)
        for arm, scale, name, color, style, point in curves:
            ax.plot(x, counts(payload, scale, arm), linestyle=style, color=color, marker=point,
                    linewidth=2.1, markersize=5.2, label=name)
        ax.legend(loc="upper right", frameon=True, facecolor="white",
                  framealpha=0.95, edgecolor="#e0e8f1", fontsize=10)
        ax.set_xlabel("Forward-KL budget in nats")
    axes[0].set_ylabel("Complete endpoints out of 802")
    fig.subplots_adjust(left=0.095, right=0.974, top=0.82, bottom=0.25, wspace=0.16)
    fig.suptitle("Top-five evidence under a KL budget", x=0.065, y=0.985,
                 ha="left", fontsize=22, fontweight="bold")
    fig.text(0.063, 0.035, "Rank-only counts ignore probability perturbation. Other points require a radius above the stated budget.",
             color="#40516b", fontsize=9.5)
    fig.savefig(output, dpi=230, metadata={"Title": "ConditionalQA forward KL shortlist robustness"})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.receipt, args.output)


if __name__ == "__main__":
    main()
