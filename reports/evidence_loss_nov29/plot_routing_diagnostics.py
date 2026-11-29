"""Draw the three matched evidence diagnostics from published JSON receipts."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

INK = "#172640"
MUTED = "#48647c"
GRID = "#dfeaf0"
BLUE = "#1766aa"
GREEN = "#137a60"
GOLD = "#b25818"


def load(directory, name):
    return json.loads((directory / f"{name}-summary.json").read_text())


def format_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9cb2c0")
    ax.tick_params(colors=MUTED, length=0, pad=7)


def draw(result_path, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 13,
                         "axes.titleweight":"bold", "axes.labelcolor":MUTED, "text.color":INK,
                         "savefig.facecolor":"#ffffff", "axes.facecolor":"#ffffff"})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    fig.subplots_adjust(left=.056, right=.982, bottom=.19, top=.75, wspace=.52)
    fig.text(.053,.94,"What the evidence loss teaches",fontsize=22,fontweight="bold")
    fig.text(.054,.877,"Native 8,192-token MuSiQue diagnostics  /  three paired seeds  /  Llama-3 8B on HPG",
             color=MUTED,fontsize=11.7)

    route = load(result_path,"mu-route-transfer")["outcomes"]["protected"]
    positions = ("early","shifted","far")
    ax = axes[0]
    for key,label,color,style in (
        ("fixed_endpoint-and-route","Fixed route training",GOLD,"--"),
        ("varied_endpoint-and-route","Varied route training",GREEN,"-"),
        ("varied_endpoint","Varied endpoint-only",BLUE,":"),
    ):
        values = [100*route[d]["all"]["hits_fraction"][key] for d in positions]
        ax.plot([0,512,1536],values,label=label,color=color,linestyle=style,linewidth=2.2,
                marker="o",markersize=5)
    ax.set_title("Bridge coverage after a move",loc="left",pad=12)
    ax.set_ylabel("Query-head hits (%)")
    ax.set_xlabel("Bridge displacement (tokens)",labelpad=7)
    ax.set_ylim(0,103)
    ax.set_xticks([0,512,1536],["0","512","1,536"])
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.legend(loc="upper right",bbox_to_anchor=(1,.95),frameon=False,fontsize=8.4,labelspacing=.48)
    format_axis(ax,"y")

    content = load(result_path,"route-content")["results"]["varied-endpoint-and-route"]["all"]["content_preference"]
    question = load(result_path,"route-query")["outcomes"]["all"]
    decisions = [content, question["both_cues"]["endpoint-and-route"],question["question"]["endpoint-and-route"]]
    ax = axes[1]
    ax.axvline(0,color="#89a4b7",linewidth=1)
    for y,record,color in zip((2,1,0),decisions,(GREEN,BLUE,BLUE),strict=True):
        mid = 100*record["mean_delta"]
        lo,hi = (100*x for x in record["paired_family_bootstrap95_given_seeds"])
        ax.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt="o",color=color,linewidth=2,capsize=3)
        ax.annotate(f"{mid:+.1f}",(mid,y),xytext=(0,10),textcoords="offset points",
                    ha="center",fontsize=9.2,fontweight="bold",color=color)
    ax.set_yticks((2,1,0),("Bridge vs.\nbackground","Two bridges,\nboth cues","Two bridges,\nquestion only"))
    ax.set_xlim(-5,47)
    ax.set_ylim(-.45,2.53)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Within-site hit contrast (points)",labelpad=7)
    ax.set_title("What changes the route?",loc="left",pad=12)
    format_axis(ax,"x")

    accuracy = load(result_path,"native-sufficiency")["outcomes"]["8192"]["protected"]["all"]
    ax = axes[2]
    metric = ("Strict","Half credit\nfor ties","Paired rank")
    for offset,(role,label,color) in zip((-.18,.18),(("control","Matched control",BLUE),
                                                    ("sufficiency","Sufficiency fit",GREEN)),strict=True):
        row = accuracy[role]
        ties = accuracy["exploratory_tie_diagnostics"][role]
        heights = [100*row["balanced_accuracy"],100*ties["tie_credit_accuracy"],100*row["matched_question_ranking"]]
        x = [i+offset for i in range(3)]
        bars = ax.bar(x,heights,width=.31,color=color,label=label,zorder=3)
        ax.bar_label(bars,labels=[f"{i:.1f}" for i in heights],padding=3,fontsize=8.8,color=color)
    ax.axhline(50,color="#a7bbc4",linestyle="--",linewidth=1.0,zorder=2)
    ax.set_xticks(range(3),metric)
    ax.set_ylim(0,69)
    ax.set_yticks([0,20,40,60])
    ax.set_ylabel("Decision or pair accuracy (%)")
    ax.set_title("Answerability and ties",loc="left",pad=12)
    ax.legend(loc="upper center",frameon=False,ncol=2,fontsize=7.8,handlelength=1.1,columnspacing=.9)
    format_axis(ax,"y")
    fig.text(.054,.065,
             "Center panel intervals resample question families conditional on the fitted seeds. Native answerability uses 116 disjoint pairs.",
             fontsize=9,color=MUTED)
    fig.savefig(output,dpi=175,bbox_inches="tight",pad_inches=.28)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_path",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    draw(args.result_path,args.output)
