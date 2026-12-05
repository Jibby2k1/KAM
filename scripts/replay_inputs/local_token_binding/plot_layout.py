"""Plot which learned quantity breaks when the table layout changes."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(gzip.decompress(args.receipts.read_bytes()))
    views = ("intact", "reverse_records", "reverse_joint", "record_gap")
    captions = ("Original", "Reverse records", "Reverse records\nand query", "Add one gap\nin records")
    model = [entry["local"]["arms"]["dot"]["pointer"] for entry in data.values()]
    background = "#fcfbf7"
    ink = "#172738"
    fig, ax = plt.subplots(figsize=(10.5, 4.75), facecolor=background)
    ax.set_facecolor(background)
    fig.subplots_adjust(left=.093, right=.97, bottom=.177, top=.735)
    fig.text(.084, .923, "Changing the format breaks lookup before it breaks reading",
             color=ink, fontsize=17, fontweight="bold")
    fig.text(.084, .846, "Frozen dot model with adjacent-token mixing and position supervision. Three paired fits.",
             color="#465b68", fontsize=10)
    xs = np.arange(len(views))
    for j, (field, name, color) in enumerate((
        ("pointer_top1", "Exact token", "#517387"),
        ("both", "Both answers", "#00736d"),
        ("forced_gold_both", "Both with forced gold", "#a45615"),
    )):
        raw = [[100 * entry[view][field] for entry in model] for view in views]
        bars = ax.bar(xs + .22 * (j - 1), [mean(row) for row in raw], width=.2,
                      color=color, label=name, zorder=3)
        ax.bar_label(bars, labels=[f"{mean(row):.1f}" for row in raw], fontsize=8.4, color=ink, padding=3)
    ax.set_xticks(xs, captions)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.set_ylim(0, 129)
    ax.set_ylabel("Held success (%)", color=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", color="#dce2df", linewidth=.7)
    fig.savefig(args.output, dpi=175, facecolor=background)
