"""Draw the public grouped relay result and the two same-dose controls."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from verify_receipts import read, verify


def draw(output):
    verify()
    stats = read("assessment-grade")["endpoints"]
    groups = ("pre-query","post-query","whole-earlier")
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "figure.facecolor":"white","axes.facecolor":"#f8fafd","text.color":"#192842",
        "axes.labelcolor":"#192842","xtick.color":"#344765","ytick.color":"#344765",
        "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#cad6e8"})
    fig,ax = plt.subplots(figsize=(8.5,4.1))
    fig.subplots_adjust(left=.12,right=.975,top=.79,bottom=.25)
    settings = [("no-cut","Original mask","#1852a0",-0.18),("direct-cue-cut","Direct cue cut","#a35618",.18)]
    for mask,label,color,offset in settings:
        rows = [stats[mask][group]["interchange"]["active"] for group in groups]
        values = [row["mean_logits"] for row in rows]
        errors = [[row["mean_logits"]-row["descriptive_95_logits"][0] for row in rows],
                  [row["descriptive_95_logits"][1]-row["mean_logits"] for row in rows]]
        bars=ax.bar([j+offset for j in range(3)],values,width=.31,
                    color=color, label=label,yerr=errors,capsize=3, error_kw={"linewidth":1.1})
        ax.bar_label(bars,[f"{value:.2f}" for value in values],padding=6,color="#192842",fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dae4f2",linewidth=.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_ylim(0,19)
    ax.set_ylabel("Shift toward donor (logits)")
    ax.set_xticks(range(3),["Pre-query\n23–38","Post-query\n39–56","Earlier rows\nwithout cue rows"])
    ax.legend(loc="upper left",frameon=True,facecolor="white",edgecolor="#cbd9ec")
    fig.text(.07,.92,"A grouped relay at the input to block 16",fontsize=19,fontweight="bold")
    fig.text(.07,.025,"128 fresh families. Bars show mean active effects with paired descriptive 95% intervals.",
             fontsize=9.5,color="#344765")
    fig.savefig(output,dpi=230,metadata={"Title":"Block-16 grouped relay effects"})


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    draw(parser.parse_args().output)
