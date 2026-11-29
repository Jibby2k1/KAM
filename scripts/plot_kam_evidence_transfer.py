#!/usr/bin/env python3
"""Plot paired endpoint transfer estimates and the measured bridge shift."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAVY = "#172B43"
TEAL = "#166B81"
ORANGE = "#9B5B24"
PURPLE = "#725A8A"
RED = "#A94947"
GRID = "#E4EAF0"


def load(folder, name):
    return json.loads((folder / name).read_text())


def plot(folder, destination):
    hotpot = load(folder, "summary.json")["outcomes"]["8192"]["retrieval"]["fresh_hotpot"]["scores"]["all"]["paired"]
    musique = load(folder, "mu-lexical-summary.json")["outcomes"]
    wiki = load(folder, "twowiki-transfer-summary.json")["outcomes"]
    position = load(folder, "direct-position-summary.json")["outcomes"]["8192"]["all"]["cells"]

    panels = [
        ("Fresh HotpotQA · 8K", "protected", hotpot["protected-evidence_protected_minus_protected-control_protected"]["mirrored"]),
        ("Fresh HotpotQA · 8K", "flash", hotpot["flash-evidence_flash_minus_flash-control_flash"]["mirrored"]),
    ]
    for width in ("4096", "8192"):
        k = f"{int(width)//1024}K"
        for mode in ("protected", "flash"):
            panels.append((f"Native MuSiQue · {k}", mode, musique[width][mode]["all"]["accuracy_effects"]["original"]))
        panels.append((f"Independent 2Wiki · {k}", "protected", wiki[width]["all"]["paired"]["evidence_minus_control"]["mirrored"]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
                         "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY})
    fig, (effect, sites) = plt.subplots(1, 2, figsize=(12.9, 5.7), gridspec_kw={"width_ratios": [1.22, 1]})
    fig.subplots_adjust(left=.15, right=.98, top=.76, bottom=.23, wspace=.42)
    fig.suptitle("Long-context evidence supervision", x=.035, y=.965, ha="left", fontsize=21, fontweight="bold")
    fig.text(.035,.865,"Paired endpoint transfer and an exact 512-token bridge shift", fontsize=12, color="#506477")
    effect.set_title("Endpoint supervision by corpus", loc="left", fontsize=13, fontweight="bold", pad=12)
    effect.axvline(0, color="#8596A6", linewidth=1)
    for at, (_, mode, row) in enumerate(panels):
        color = TEAL if mode == "protected" else ORANGE
        marker = "o" if mode == "protected" else "s"
        lower, upper = (100*x for x in row["paired_family_bootstrap95_given_seeds"])
        point = 100*row["mean_delta"]
        effect.plot((lower,upper), (at,at), linewidth=1.8, color=color, solid_capstyle="round", zorder=2)
        effect.scatter([point],[at], color=color, marker=marker, s=33, zorder=3)
    labels = [row[0] if i == 0 or row[0] != panels[i-1][0] else "" for i, row in enumerate(panels)]
    effect.set_yticks(range(len(panels)), labels, fontsize=9.5)
    effect.invert_yaxis()
    effect.set_xlim(-23, 42)
    effect.set_xlabel("Paired accuracy change (percentage points)", fontsize=10)
    effect.grid(axis="x", color=GRID, linewidth=.75)
    proxies = [Line2D([0],[0], color=color, marker=marker, label=label) for color,marker,label in (
        (TEAL,"o","Protected inference"), (ORANGE,"s","Flash inference"))]
    effect.legend(handles=proxies, loc="upper left", bbox_to_anchor=(0,-.17), ncols=2, frameon=False, fontsize=9)

    sites.set_title("8K bridge position intervention", loc="left", fontsize=13, fontweight="bold", pad=12)
    for key, color, label in (("endpoint", TEAL,"Endpoint-only"), ("static-pin",PURPLE,"Fixed pin"), ("route-trained",RED,"Route-trained")):
        before, after = (position[f"{key}_{name}"] for name in ("early", "shifted"))
        start, end = ((100*c["hit_rate"], 100*c["accuracy"]) for c in (before,after))
        sites.plot((start[0],end[0]),(start[1],end[1]), color=color, alpha=.75, linewidth=1.6, label=label)
        sites.scatter(*start, s=44, color=color, zorder=3)
        sites.scatter(*end, s=44, facecolor="white", edgecolor=color, linewidth=1.7, zorder=4)
    sites.set_xlabel("Bridge hits across audited heads (%)", fontsize=10)
    sites.set_ylabel("Mirrored endpoint accuracy (%)", fontsize=10)
    sites.set(xlim=(0,104), ylim=(40,62))
    sites.grid(color=GRID, linewidth=.75)
    sites.legend(loc="upper left", bbox_to_anchor=(0,-.17), ncols=3, frameon=False, fontsize=8.6)
    sites.text(.03,.94,"Filled · early      Open · shifted", transform=sites.transAxes, fontsize=9, va="top", color="#506477")
    for axis in (effect,sites):
        axis.set_axisbelow(True)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.spines["bottom"].set_color("#A8B6C2")
        axis.tick_params(length=0)
    fig.text(.035,.035,"Intervals resample question families conditional on three fitted seeds. The right panel uses the second 2Wiki holdout.",
             fontsize=9, color="#506477")
    fig.savefig(destination, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)
