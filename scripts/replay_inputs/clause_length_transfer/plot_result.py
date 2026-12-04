"""Rebuild the published generated clause-length figure from aggregate counts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


RECEIPT_SHA = "8fff17d12eac174410dc2c1ab9fcbcd0f6f5d1553511ddb55b12149466706c51"
ARMS = {"covariance": ("Covariance", "#086c7e", "o"),
        "self_attention": ("Contextual self-attention", "#a34325", "s")}
INK, SUBTLE, GRID = "#182833", "#52636c", "#dfe7ea"


def validate(receipt):
    ages = receipt["distinct_family_ages"]
    probabilities = {}
    for name in ("seen", "unseen"):
        role = receipt[name]
        fits = role["fit_counts_by_age_length_and_gap"]
        n = len(fits) * len(role["lengths"]) * role["family_count_per_fit_and_length"]
        if n != 36_864:
            raise ValueError("Unexpected strict family denominator")
        probabilities[name] = {}
        for arm in ARMS:
            trajectory = []
            for age in map(str, ages):
                cells = [cell for fit in fits.values() for length in fit[age].values() for cell in length.values()]
                correct = sum(cell["strict_counts"][arm] for cell in cells)
                if sum(cell["families"] for cell in cells) != n or correct != role["pooled_counts_by_age"][age][arm]:
                    raise ValueError("Pooled counts disagree with the individual fitted cells")
                trajectory.append(correct / n)
            probabilities[name][arm] = trajectory
    contrasts = receipt["unseen_covariance_minus_self_attention"]["contrasts"]
    covariance, attention = (probabilities["unseen"][arm] for arm in ARMS)
    effects = [a - b for a, b in zip(covariance, attention, strict=True)]
    for rule, effect in zip(contrasts.values(), (sum(effects[:3]) / 3, effects[-1]), strict=True):
        if not math.isclose(rule["estimate"], effect, rel_tol=0, abs_tol=1e-13):
            raise ValueError("A primary effect disagrees with the verified counts")
    return ages, probabilities, contrasts


def style(axis, grid):
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, pad=7, labelsize=10, colors=SUBTLE)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.8)


def render(receipt, output):
    ages, accuracy, contrasts = validate(receipt)
    fig, (curve, effect) = plt.subplots(1, 2, figsize=(11.5, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=.10, right=.967, top=.72, bottom=.235, wspace=.37)
    fig.text(.10, .92, "Learning how clauses bind across unseen lengths", color=INK,
             fontsize=22, fontweight="bold")
    fig.text(.10, .853, "Train on 3, 4 and 6 clauses. Test the same matching problem on 8, 12 and 16.",
             color=SUBTLE, fontsize=11)
    for arm, (name, color, marker) in ARMS.items():
        for panel, linestyle, alpha in (("seen", "--", .62), ("unseen", "-", 1.0)):
            curve.plot(range(len(ages)), accuracy[panel][arm], color=color, linestyle=linestyle,
                       alpha=alpha, marker=marker, markersize=6, markerfacecolor="white",
                       markeredgewidth=1.4, linewidth=1.9)
    curve.set_title("Strict pair accuracy", loc="left", fontsize=14, color=INK, pad=10)
    curve.set(ylim=(.46, 1.045), xlim=(-.22, 3.22), xticks=range(len(ages)),
              xticklabels=[f"{age:,}" for age in ages], yticks=(.5, .6, .7, .8, .9, 1))
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.set_xlabel("Distinct training labels", labelpad=9, color=INK)
    style(curve, "y")
    handles = [Line2D([], [], color=color, marker=marker, label=label)
               for label, color, marker in ARMS.values()]
    handles.extend(Line2D([], [], color=SUBTLE, linestyle=ls, label=label)
                   for ls, label in (("-", "Unseen lengths"), ("--", "Seen lengths")))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.104, .100),
               ncol=4, frameon=False, handlelength=1.8, fontsize=9.4, labelcolor=INK)

    effect.set_title("Covariance gain on unseen lengths", loc="left", fontsize=14, color=INK, pad=10)
    effect.set(xlim=(-3, 21), ylim=(-.62, 1.62), xticks=(-2, 0, 5, 10, 15, 20), yticks=[])
    style(effect, "x")
    effect.axvline(0, color=SUBTLE, linewidth=1.1, linestyle=":")
    effect.set_xlabel("Percentage points, simultaneous 95% intervals", labelpad=9, color=INK, fontsize=9.5)
    for location, key, label, threshold in (
        (1, "early_mean", "Early average", 5),
        (0, "terminal_noninferiority", "8,192 labels", -2),
    ):
        row = contrasts[key]
        low, high = [100 * x for x in row["simultaneous_95_interval"]]
        estimate = 100 * row["estimate"]
        effect.hlines(location, low, high, color=ARMS["covariance"][1], linewidth=3)
        effect.vlines([low, high], location - .07, location + .07, color=ARMS["covariance"][1], linewidth=1.6)
        effect.scatter(estimate, location, s=40, marker="D", color=ARMS["covariance"][1], zorder=3)
        effect.scatter(threshold, location, s=28, marker="x", color=SUBTLE, zorder=3)
        effect.text(-2.65, location+.24, label, color=INK, fontsize=10, fontweight="semibold")
        effect.text(20.6, location-.28, f"+{estimate:.2f} [{low:.2f}, {high:.2f}]", ha="right", color=INK, fontsize=9.8)
    effect.text(.99, -.375, "×  Registered point or lower-bound threshold", color=SUBTLE,
                transform=effect.transAxes, ha="right", fontsize=8.8)
    fig.text(.10, .043, "Generated covariance labels · 12 paired fits · 36,864 strict families per held role",
             color=SUBTLE, fontsize=8.7)
    timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(output.with_suffix(".png"), dpi=220)
    fig.savefig(output.with_suffix(".pdf"),
                metadata={"Title": "Clause-length transfer", "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path, help="Output filename without an extension")
    args = parser.parse_args()
    raw = args.receipt.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT_SHA:
        parser.error("The aggregate digest differs from the verified receipt")
    if any(args.output.with_suffix(extension).exists() for extension in (".png", ".pdf")):
        parser.error("Both output paths must be new")
    render(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
