"""Plot frozen cross-fit WikiSQL OV energy capture from the safe geometry receipt."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "eea8cbc213e91a29abd55ed75bc4ecce842642a29c25d8f470393403d04214bf"
PROTOCOL_SHA256 = "7ad5f3b047f0fb581bb5a368c2e273a13c03a6e229d24910db6d1e115830352f"
STUDY = "kam-wikisql-cross-fit-ov-geometry-v1"
SEEDS = (731201, 731211, 731221)
BLOCKS = (8, 16, 24, 32)
SERIES = (
    ("own", "Recipient’s own continuation", "#263746", "o"),
    ("delta", "Other fit’s continuation", "#057078", "s"),
    ("parent", "Other fit’s parent", "#a65320", "^"),
)
INK, MUTED, GRID = "#243341", "#4b5c69", "#dee6eb"


def range_for(values, summary, *, rows=6):
    estimate = (min(values), mean(values), max(values))
    fields = ("minimum", "mean", "maximum")
    if not (summary["rows"] == summary["defined"] == rows
            and all(0 <= x <= 1 and isclose(x, summary[field], rel_tol=1e-13, abs_tol=1e-15)
                    for x, field in zip(estimate, fields, strict=True))):
        raise ValueError("The plotted range disagrees with the authenticated summary")
    return estimate


def read_receipt(source):
    raw = source.read_bytes()
    receipt_pin = sha256(raw).hexdigest()
    protocol_pin = sha256((HERE / "CROSS_FIT_OPERATOR_PROSPECT.md").read_bytes()).hexdigest()
    if receipt_pin != SOURCE_SHA256 or protocol_pin != PROTOCOL_SHA256:
        raise ValueError("The frozen aggregate or protocol changed")
    receipt = json.loads(raw)
    layers = receipt["layers"]
    design = receipt["design"]
    if (receipt["study"] != STUDY or receipt["provenance"]["protocol_sha256"] != protocol_pin
            or design["top_dimension"] != 5 or tuple(design["seed_order"]) != SEEDS
            or tuple(r["decoder_block"] for r in layers) != BLOCKS):
        raise ValueError("The geometry receipt has an unexpected design or layer roster")

    data = {axis: {key: [] for key, *_ in SERIES if axis == "output" or key != "own"}
            for axis in ("output", "input")}
    for layer in layers:
        pairs = layer["ordered_pairs"]
        seen = {(r["donor_seed"], r["recipient_seed"]) for r in pairs}
        if len(pairs) != 6 or seen != set(permutations(SEEDS, 2)):
            raise ValueError("Expected all six ordered pairs without repetition")
        summary = layer["summary"]
        own = {}
        for row in pairs:
            seed, value = row["recipient_seed"], row["recipient_delta_own_top_five_ceiling"]
            if own.setdefault(seed, value) != value:
                raise ValueError("The own-fit ceiling changed with donor identity")
        data["output"]["own"].append(range_for(list(own.values()), summary["recipient_delta_own_top_five_ceiling"]))
        for axis in ("output", "input"):
            for key in ("delta", "parent"):
                metric = f"donor_{key}_capture"
                points = [r["axes"][axis][metric] for r in pairs]
                data[axis][key].append(range_for(points, summary["axes"][axis][metric]))
    return data


def panel(ax, data, title, tick_marks, limit):
    ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=11, pad=8)
    ax.set_ylim(0, limit)
    ax.set_xlim(-0.54, len(BLOCKS) - 0.46)
    ax.set_yticks(tick_marks, labels=[f"{t:.0%}" for t in tick_marks])
    ax.set_xticks(range(len(BLOCKS)), BLOCKS)
    ax.grid(axis="y", color=GRID, lw=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=9.3, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    offsets = {"own": 0.0, "delta": -0.13, "parent": 0.13}
    for key, _, color, marker in SERIES:
        for i, (low, estimate, high) in enumerate(data.get(key, ())):
            ax.errorbar(i + offsets[key], estimate, [[estimate - low], [high - estimate]],
                        fmt=marker, markersize=5.4, markeredgewidth=1.35,
                        markerfacecolor="white" if key == "parent" else color, markeredgecolor=color,
                        color=color, linewidth=1.3, elinewidth=1.3, capsize=3.6, zorder=3)


def plot(data, destination):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(7.1, 5.6), facecolor="white",
                                          gridspec_kw={"height_ratios": [1.23, 1]})
        fig.subplots_adjust(left=0.114, right=0.958, bottom=0.174, top=0.747, hspace=0.54)
        fig.text(0.072, 0.956, "Low-dimensional updates overlap only partly", va="top",
                 fontsize=15.3, weight="bold", color=INK)
        fig.text(0.072, 0.895, "Share of the recipient’s OV update energy captured by five leading directions",
                 va="top", fontsize=10, color=MUTED)
        legend = [Line2D([], [], linestyle="none", marker=marker, markeredgecolor=color, markeredgewidth=1.35,
                         markerfacecolor="white" if key == "parent" else color, markersize=6.8, label=label)
                  for key, label, color, marker in SERIES]
        fig.legend(handles=legend, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.069, 0.852),
                   labelcolor=INK, fontsize=9.2, handlelength=1.25, handletextpad=0.43, columnspacing=1.25)

        panel(upper, data["output"], "A   Output space", [0, 0.25, 0.50, 0.75, 1], 1.03)
        panel(lower, data["input"], "B   Input space", [0, 0.05, 0.10, 0.15, 0.20], 0.215)
        lower.set_xlabel("Decoder block", fontsize=10, color=INK, labelpad=7)
        fig.text(0.072, 0.046, "Points are means. Whiskers span the six ordered fit pairs, or three recipients for the own-fit ceiling.",
                 fontsize=8.2, color=MUTED, va="bottom")
        fig.text(0.072, 0.023, "Update = endpoint minus parent. Energy = squared Frobenius norm.",
                 fontsize=8.2, color=MUTED, va="bottom")

        fig.savefig(destination.with_suffix(".png"), dpi=300, facecolor="white",
                    metadata={"Description": f"Source SHA-256: {SOURCE_SHA256}"})
        fig.savefig(destination.with_suffix(".pdf"), facecolor="white",
                    metadata={"Title": "Cross-fit WikiSQL OV subspace capture",
                              "Subject": f"Safe aggregate SHA-256: {SOURCE_SHA256}",
                              "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--output", type=Path,
                        default=HERE.parents[3] / "docs/demo/media/wikisql-cross-fit-operator")
    args = parser.parse_args()
    plot(read_receipt(args.aggregate), args.output)


if __name__ == "__main__":
    main()
