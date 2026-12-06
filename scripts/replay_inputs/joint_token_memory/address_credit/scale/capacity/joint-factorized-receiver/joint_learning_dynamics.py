"""Decompose development NLL differences using the checkpoint's neutral receiver."""
import argparse
import json
from pathlib import Path

import numpy as np

from plot_joint_factor import COLORS, INK, STEPS, style, plt

WIDTHS = (192, 288)
SEEDS = (220517, 220531, 220549)
ARMS = ("factorized", "mixture")
TERMS = (
    ("total", "Final prediction", "#243a4b"),
    ("neutral", "Neutral receiver on the trained model", "#245d88"),
    ("correction", "Direct effect of the receiver correction", COLORS["mixture"]),
)


def decompose(receipts, widths):
    cases = {(r["width"], r["seed"], r["arm"]): r for r in receipts}
    if len(cases) != len(receipts):
        raise ValueError("duplicate fit receipt")
    result = {}
    for width in widths:
        values = {name: [] for name, _, _ in TERMS}
        for seed in SEEDS:
            pair = [cases[width, seed, arm] for arm in ARMS]
            for key in ("order_sha256", "origin", "tape", "bank", "params", "protocol", "gpu"):
                if pair[0][key] != pair[1][key]:
                    raise ValueError(f"unmatched {key} at width {width}, seed {seed}")
            for row in pair:
                if row["smoke"] or set(row["checkpoints"]) != set(map(str, STEPS)):
                    raise ValueError("incomplete full fit")
            total, neutral, direct = [], [], []
            for step in STEPS:
                f, m = (row["checkpoints"][str(step)] for row in pair)
                expected_exposure = step * 8 * 128
                if any(r["total_targets"] != 32768 or r["exposure"] != expected_exposure
                       for r in (f, m)):
                    raise ValueError("development denominator or training exposure changed")
                total.append(m["nll"] - f["nll"])
                neutral.append(m["global_uncorrected_nll"] - f["global_uncorrected_nll"])
                direct.append((f["global_uncorrected_nll"] - f["nll"]) -
                              (m["global_uncorrected_nll"] - m["nll"]))
            np.testing.assert_allclose(total, np.add(neutral, direct), rtol=0, atol=1e-12)
            np.testing.assert_allclose([total[0], neutral[0], direct[0]], 0, rtol=0, atol=3e-6)
            for name, row in zip(values, (total, neutral, direct), strict=True):
                values[name].append(row)
        result[str(width)] = values
    return dict(steps=STEPS, seeds=SEEDS, validation_targets=32768, widths=result)


def plot(result, out):
    panels = result["widths"]
    fig, axes = plt.subplots(1, len(panels), squeeze=False, sharey=True,
                             figsize=(6 * len(panels) + .7, 5.6), facecolor="#f7f8f4")
    fig.subplots_adjust(left=.12, right=.96, top=.75, bottom=.24, wspace=.12)
    fig.text(.07, .93, "Where does the training advantage appear?", weight="bold",
             fontsize=18, color=INK)
    fig.text(.07, .86, "Archived validation text · positive values favor the factorized receiver",
             fontsize=10, color=INK)
    for ax, (width, vals) in zip(axes[0], panels.items(), strict=True):
        style(ax)
        for name, label, color in TERMS:
            values = 1000 * np.asarray(vals[name])
            ax.fill_between(STEPS, values.min(0), values.max(0), color=color, alpha=.11)
            ax.plot(STEPS, values.mean(0), color=color, lw=2, marker="o", ms=3, label=label)
        ax.set_title(f"Width {width}", loc="left", color=INK, weight="bold")
        ax.set_xticks((0, 512, 1024, 2048))
        ax.set_xlabel("Optimizer steps", color=INK)
    axes[0, 0].set_ylabel("Paired NLL gain (millinats/token)", color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .035),
               frameon=False, fontsize=8, ncols=2 if len(panels) == 1 else 3)
    fig.savefig(out, dpi=161)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--widths", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    args = parser.parse_args()
    data = decompose(json.loads(args.receipts.read_text()), args.widths)
    args.summary.write_text(json.dumps(data, indent=2) + "\n")
    plot(data, args.figure)
