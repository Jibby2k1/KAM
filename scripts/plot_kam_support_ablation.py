#!/usr/bin/env python3
"""Plot the paired changes caused by interventions on learned support values."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE, INK, MUTED, GRID = "#fbfaf7", "#1c2833", "#506576", "#d8e3e8"
METHODS = (("uniform", "Equal weight for the four selected values"),
           ("derangement", "Reassign values to different fixed keys"),
           ("common", "Give every key the same mean value"),
           ("disabled", "Disable the learned support read"))
CORPORA = (("govreport", "GovReport", "#176d68", -.13, "o"), ("wikitext", "WikiText", "#8c502e", .13, "s"))


def draw(data, output):
    spec = json.loads(data.read_bytes())
    assert spec["protocol"] == "kam-fixed-adapter-support-ablation-v1"
    figure, ax = plt.subplots(figsize=(10.2, 4.45), facecolor=PAGE)
    figure.subplots_adjust(left=.37, right=.94, top=.73, bottom=.20)
    figure.text(.06,.91,"Learned values and their assignments matter",fontsize=19,weight="bold",color=INK)
    figure.text(.06,.835,"Changes from native fixed-memory KAM on paired 4K windows",
                fontsize=10,color=MUTED)
    ax.set_facecolor(PAGE)
    ax.set_xlim(-.3,16.5)
    ax.set_ylim(3.53,-.53)
    ax.set_yticks(range(len(METHODS)), [label for _,label in METHODS])
    ax.set_xticks((0, 3, 6, 9, 12, 15), ("0%", "+3%", "+6%", "+9%", "+12%", "+15%"))
    ax.tick_params(axis="both",length=0,pad=5,labelsize=9,colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=MUTED, linewidth=1.2, alpha=.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for corpus, label, color, shift, marker in CORPORA:
        for i,(name, _) in enumerate(METHODS):
            delta = spec["results"][corpus]["changes"][name]
            x, low, high = (100 * y for y in (delta["mean"], *delta["paired95"]))
            ax.errorbar(x,i+shift,xerr=[[x-low],[high-x]],fmt=marker,color=color,capsize=3,
                        markersize=5.2,linewidth=1.5,label=label if i == 0 else None)
            ax.text(high+.24,i+shift,f"+{x:.1f}%",fontsize=8.4,color=color,va="center")
    ax.legend(loc="lower right",bbox_to_anchor=(1.,1.04),frameon=False,ncols=2,labelcolor=INK,fontsize=9)
    figure.text(.06,.082,"Higher perplexity means worse next-token predictions. Bars show paired 95% intervals.",
                fontsize=8.5,color=MUTED)
    figure.savefig(output,dpi=160,facecolor=PAGE)
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    draw(a.data,a.output)
