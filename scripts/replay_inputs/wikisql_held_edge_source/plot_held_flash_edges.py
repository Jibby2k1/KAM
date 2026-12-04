"""Render the fixed development and held WikiSQL Flash attention-edge receipts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


INK, MUTED, GRID = "#202a36", "#505e6b", "#e3e9ed"
DEVELOPMENT, HELD = "#56718c", "#82509a"
DEV_PIN = "c00bb2b9d1bacd0f92c36ccb5b7719b394b16b95ecd27af444beb491863c07e8"
HELD_PIN = "8eb47a50537617d0a3b8cdb4a0f82548f62c4206d2d2068d118ed43aa28bb549"
ARMS = (("flash", "Unchanged Flash"), ("flash_sham", "Rotated edit"),
        ("flash_background", "Matched background edit"), ("flash_removal", "Remove evidence reads"))


def load(path, pin, study):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"published aggregate does not match the expected bytes: {path.name}")
    receipt = json.loads(raw)
    if receipt["study"] != study or receipt["paired_components"] != 48 or receipt["mirrors_per_world"] != 2:
        raise ValueError("the receipt differs from the registered WikiSQL cohort and mirrors")
    return receipt


def plot_data(dev, held):
    if (held["development_receipt_sha256"] != DEV_PIN or held["decision"] != "held_primary_pass"
            or dev["seeds"] != held["fixed_seeds"] or len(dev["seeds"]) != 3
            or not dev["audit"]["native_stock_margins_exact_all_cases"]
            or not held["fidelity"]["stock_margins_exact_all_cases"]):
        raise ValueError("the published development and held runs differ in registered scope or provenance")
    counts = {}
    for split, receipt, strict in (("Development", dev, "strict_factual_and_changed_both_mirrors"),
                                   ("Held", held, "strict_factual_changed_joint")):
        counts[split] = []
        for arm, _ in ARMS:
            score = receipt["scores"][arm][strict]
            count = score["correct"]
            if score["denominator"] != 144 or not 0 <= count <= 144 or sum(score["correct_by_seed"]) != count:
                raise ValueError("the strict both-world, both-order denominator changed")
            counts[split].append(count)
    contrasts = []
    for receipt, key, interval in (
        (dev, "flash_removal_loss_beyond_sham", "simultaneous_95_interval"),
        (held, "evidence_removal_loss_beyond_rotated_sham", "paired_95_interval"),
    ):
        row = receipt["contrasts"][key]["factual_and_changed"]
        mean, lo, hi = row["mean"], *row[interval]
        if not all(map(math.isfinite, (mean, lo, hi))) or not lo <= mean <= hi:
            raise ValueError("invalid preregistered margin contrast")
        contrasts.append((mean, lo, hi))
    return counts, contrasts


def style(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.8)
    axis.spines[["right", "top", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED, labelsize=9.4)


def strict_counts(axis, counts):
    axis.set_title("Strict correctness", loc="left", color=INK, fontsize=11.8, fontweight="bold", pad=10)
    for label, color, offset, hatch in (("Development", DEVELOPMENT, -.16, "///"), ("Held", HELD, .16, None)):
        y = [index + offset for index in range(len(ARMS))]
        axis.barh(y, counts[label], height=.245, color=color if hatch is None else "white",
                  edgecolor=color, linewidth=1.05, hatch=hatch, zorder=2)
        for position, value in zip(y, counts[label], strict=True):
            axis.text(value + 3, position, f"{value}", color=color, fontsize=9.1, va="center")
    axis.set(ylim=(3.48, -.48), xlim=(0, 144), xticks=(0, 36, 72, 108, 144))
    axis.set_yticks(range(len(ARMS)), [label for _, label in ARMS])
    axis.set_xlabel("Correct case–fit pairs (out of 144)", color=INK, labelpad=10)
    style(axis)


def margin_effects(axis, effects):
    axis.set_title("Gold-answer margin loss", loc="left", color=INK, fontsize=11.8, fontweight="bold", pad=10)
    for y, (name, color, marker, (mean, low, high)) in enumerate(
        zip(("Development", "Held"), (DEVELOPMENT, HELD), ("o", "D"), effects, strict=True)
    ):
        axis.hlines(y, low, high, color=color, linewidth=2.1)
        axis.vlines((low, high), y - .045, y + .045, color=color, linewidth=1.35)
        axis.scatter(mean, y, marker=marker, color=color, s=34, zorder=3)
        axis.annotate(f"+{mean:.3f} [{low:.3f}, {high:.3f}]", (mean, y), xytext=(0, -20),
                      textcoords="offset points", ha="center", va="top", color=color, fontsize=9.5)
        axis.text(.045, y, name, color=color, ha="left", va="center", fontsize=9.4)
    axis.axvline(0, color=MUTED, linewidth=.9, zorder=0)
    axis.set(xlim=(0, 2.53), ylim=(1.68, -.48), xticks=(0, .5, 1, 1.5, 2, 2.5), yticks=())
    axis.set_xlabel("Removal relative to rotated edit (logits)", color=INK, labelpad=10)
    style(axis)


def render(data, output):
    counts, effects = data
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (strict_axis, margin_axis) = plt.subplots(1, 2, figsize=(10.8, 4.7), facecolor="white",
                                                     gridspec_kw={"width_ratios": [1.20, 1]})
        fig.subplots_adjust(left=.213, right=.950, bottom=.255, top=.768, wspace=.38)
        fig.text(.067, .948, "Removing direct table reads disrupts WikiSQL answers", color=INK,
                 fontsize=16.7, fontweight="bold", va="top")
        fig.text(.067, .877, "Frozen Flash reader · original and edited tables · both answer orders",
                 color=MUTED, fontsize=10.1, va="top")
        strict_counts(strict_axis, counts)
        margin_effects(margin_axis, effects)
        legend = (Patch(facecolor="white", edgecolor=DEVELOPMENT, hatch="///", label="Development"),
                  Patch(facecolor=HELD, edgecolor=HELD, label="Held"))
        fig.legend(handles=legend, loc="center", bbox_to_anchor=(.400, .112), ncols=2, frameon=False,
                   handletextpad=.45, labelcolor=MUTED, fontsize=9)
        fig.text(.067, .053, "Each split has 48 table families × 3 fixed fits. Paired 95% intervals adjust for two contrasts in development.",
                 color=MUTED, fontsize=8.7)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--development", type=Path, default=script.parent.parent /
                        "oracle_value_path/wikisql_edge_bundle/edge-bundle.safe.json")
    parser.add_argument("--held", type=Path, default=script.with_name("held-flash-edge.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/wikisql-held-flash-edges")
    args = parser.parse_args()
    dev = load(args.development, DEV_PIN, "kam-wikisql-evidence-edge-bundle-v1")
    held = load(args.held, HELD_PIN, "kam-wikisql-held-flash-edge-owner-grade-v1")
    render(plot_data(dev, held), args.output)


if __name__ == "__main__":
    main()
