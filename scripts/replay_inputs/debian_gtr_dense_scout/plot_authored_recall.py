"""Plot the sealed authored-query candidate recall by shortlist depth."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(receipt, output):
    report = json.loads(receipt.read_bytes())
    counts = report["recall_counts"]["body"]
    cases = report["paired_body_and_verbatim_cases"]
    depths = (16, 32, 64, 128)
    series = (
        ("lexical", "Lexical fusion", "#92684d", "o"),
        ("dense", "Frozen GTR", "#4b618c", "s"),
        ("hybrid", "Lexical + GTR", "#11747b", "D"),
    )
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    canvas = "#fcfbf8"
    fig.patch.set_facecolor(canvas)
    ax.set_facecolor(canvas)
    for method, label, color, marker in series:
        y = [100 * counts[method][str(k)]["joint"] / cases for k in depths]
        ax.plot(depths, y, label=label, color=color, marker=marker, lw=2.2, markersize=6)
        offsets = {"lexical": -1.8, "dense": 0.5, "hybrid": 0.5}
        ax.text(133, y[-1] + offsets[method], f"{y[-1]:.1f}%", va="center", ha="left", color=color, weight="bold")
    ax.axhline(95, lw=1.3, ls=(0, (4, 3)), color="#778381")
    ax.text(16.5, 95.9, "95% candidate readiness target", fontsize=9, color="#536160", va="bottom")
    ax.grid(axis="y", color="#bcc5c3", alpha=.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#7d8b90")
    ax.tick_params(axis="both", length=0)
    ax.set_xscale("log", base=2)
    ax.set_xlim(14.5, 156)
    ax.set_xticks(depths, [str(k) for k in depths])
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("Candidate depth per capture")
    ax.set_ylabel("Recall across both dates")
    ax.set_title("Candidate recall on authored wording", loc="left", fontweight="bold", fontsize=15)
    ax.legend(loc="lower right", frameon=False, ncol=1, fontsize=10)
    fig.text(.11, .055, "163 paired cases from one signed development block. Candidate profiles contain synopses.",
             fontsize=9, color="#536160")
    fig.subplots_adjust(left=.11, right=.94, bottom=.19, top=.86)
    fig.savefig(output, dpi=170, facecolor=canvas, metadata={"Title": "Candidate recall on authored wording"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.receipt, args.output)
