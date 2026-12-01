#!/usr/bin/env python3
"""Plot the frozen voice-binding key-swap outcome and component score ranges."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

CELL = "silu_q_silu_k"
INK = "#15253a"
MUTED = "#536983"
GRID = "#dfe7ee"
FULL = "#4156a0"
MASKED = "#0b7074"
NEGATIVE = "#a23942"


def format_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=7, colors=INK, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def accuracy_panel(ax, result):
    methods = (("full_raw", "All candidate records", FULL), ("full_key_mask", "Exact key mask", MASKED))
    scenarios = (("pos_middle_near0", "Original key"), ("reference_swap", "Switched key"))
    for i, (key, label, color) in enumerate(methods):
        for j, (case, _) in enumerate(scenarios):
            item = result["metrics"][key][CELL][case]
            rate = item["row_accuracy_or_correct_abstention"]["mean"]
            n = item["rows"]
            assert n == 192 and rate in (0, 1)
            y = 1-j + (.15 if i==0 else -.15)
            ax.barh(y, rate, height=.23, color=color, label=label if j==0 else None)
            ax.text(rate+.027,y,f"{int(rate*n)}/{n}",va="center",color=INK,fontsize=9.5)
    ax.set(xlim=(-.01,1.2),ylim=(-.36,1.36),yticks=(1,0),yticklabels=[v[1] for v in scenarios])
    ax.set_xticks([0,.25,.5,.75,1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    ax.set_xlabel("Correct queried role",color=MUTED,fontsize=10)
    ax.set_title("Same checkpoints, changing the address",loc="left",color=INK,fontsize=13,pad=10,weight="bold")
    ax.legend(loc="upper left",bbox_to_anchor=(-.02,-.25),frameon=False,ncols=2,labelcolor=INK,fontsize=8.5,columnspacing=1)
    format_axis(ax)


def score_panel(ax, result):
    scores = result["atomic_score_readback"]["full"][CELL]
    for y, (key, label, color) in enumerate((("nonmatch", "Other records", NEGATIVE), ("match", "Matching record", MASKED))):
        values = [value for name, row in scores.items() if name.split("/")[0]==key
                  for value in row["signed_margin_by_frozen_seed"]]
        assert len(values) == 20
        ax.plot([min(values),max(values)],[y,y],color=color,linewidth=4,solid_capstyle="round")
        ax.scatter(values,[y]*len(values),s=24,color=color,edgecolor="white",linewidth=.5,zorder=3)
        ax.text(min(values),y+.15,f"{min(values):.2f}",fontsize=8.5,color=INK,ha="center")
        ax.text(max(values),y+.15,f"{max(values):.2f}",fontsize=8.5,color=INK,ha="center")
    ax.axvline(0,color=MUTED,linewidth=1,alpha=.75)
    ax.set(xlim=(-46,37),ylim=(-.36,1.36),yticks=(1,0),yticklabels=("Matching record","Other records"))
    ax.set_xticks([-40,-20,0,20])
    ax.set_xlabel("Margin toward that record’s own grammatical answer",color=MUTED,fontsize=9.5)
    ax.set_title("What the unmasked head adds up",loc="left",color=INK,fontsize=13,pad=10,weight="bold")
    format_axis(ax)


def main(source, output):
    result = json.loads(source.read_bytes())
    assert result["total_seed_count"] == 5 and not result["used_new_fit"]
    plt.rcParams.update({"font.family":"DejaVu Sans"})
    fig, axes = plt.subplots(1,2,figsize=(12.4,4.5),facecolor="white")
    fig.subplots_adjust(left=.134,right=.971,bottom=.28,top=.70,wspace=.46)
    fig.text(.045,.91,"Does the reader follow a different valid key?",color=INK,fontsize=21,weight="bold")
    fig.text(.046,.831,"Generated active/passive records. Five frozen seeds share the displayed outcome.",color=MUTED,fontsize=10)
    accuracy_panel(axes[0],result)
    score_panel(axes[1],result)
    fig.text(.046,.059,"Switching the key keeps the context, role prompt and two candidate names fixed.",color=MUTED,fontsize=8.8)
    fig.savefig(output,dpi=160,facecolor="white",metadata={"Title":"Valid event-key swap with a frozen nonlinear reader"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("aggregate",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    main(args.aggregate,args.output)
