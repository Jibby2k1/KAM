"""Plot the route allocation over training and the gate/vote response geometry."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PARTS = (
    ("base_lexical","Base and lexical","#175e81"),
    ("gate","Gate","#a35318"),
    ("vote","Selected vote","#23835f"),
    ("full","Intact difference","#28313b"),
)


def draw(summary, dest):
    ages = summary["ages"]
    steps = sorted(ages,key=int)
    x = np.asarray([int(s)*1024/1e6 for s in steps])
    fig, ax = plt.subplots(2, 2, figsize=(9.3,6.8),layout="constrained")
    for col,(arm,label) in enumerate((("dot","NLL-only dot"),("sham","Age-shifted labels"))):
        ax[0,col].set_title(f"Correct labels vs. {label}",fontweight="bold")
        ax[0,col].axhline(0,color="#9196a0",linewidth=.8)
        for i,(m,name,color) in enumerate(PARTS):
            vals = [ages[s][arm]["all"]["contrasts"][m] for s in steps]
            y = np.array([v["mean"] for v in vals])
            lo,hi = np.array([v["source_seed_ci"] for v in vals]).T
            offset = (i-1.5)*.035
            ax[0,col].plot(x+offset,y,color=color,marker="o",markersize=3.5,
                           linestyle="--" if m=="full" else "-",label=name)
            ax[0,col].vlines(x+offset,lo,hi,color=color,alpha=.7)
        ax[0,col].set_xticks(x, [f"{v:.2f}" if v else "0" for v in x])
        ax[0,col].set_xlabel("Supervised targets seen (millions)")
        ax[0,col].grid(axis="y",alpha=.15)
        ax[0,col].spines[["top","right"]].set_visible(False)
    lo = min(a.get_ylim()[0] for a in ax[0])
    hi = max(a.get_ylim()[1] for a in ax[0])
    for a in ax[0]:
        a.set_ylim(lo,hi)
    ax[0,0].set_ylabel("Log-likelihood gain\n(nats per token)")
    ax[0,0].legend(frameon=False,fontsize=8,loc="best")
    for col,arm in enumerate(("dot","sham")):
        panel = ages[steps[-1]][arm]["eligible"]["contrasts"]
        cells = (("gate_open_vote_down","gate_open_vote_up"),
                 ("gate_shut_vote_down","gate_shut_vote_up"))
        a = ax[1,col]
        z = np.asarray([[panel[k]["mean"]*100 for k in row] for row in cells])
        a.imshow(z,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        for y_i,row in enumerate(z):
            for x_i,pct in enumerate(row):
                a.text(x_i,y_i,f"{pct:.1f}%",ha="center",va="center",
                       fontsize=12,color="white" if pct>62 else "#142b43",fontweight="bold")
        a.set_xticks((0,1),("Target vote falls","Target vote rises"))
        a.set_yticks((0,1),("Gate opens","Gate closes"))
        a.set_title("Final checkpoint · eligible targets",fontsize=10)
        a.set_xlabel(f"{100-z.sum():.1f}% have an unchanged gate or vote",fontsize=9)
    fig.suptitle("How a fitted memory turns retrieval into probability",fontweight="bold",fontsize=15)
    fig.savefig(dest,dpi=185,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a = p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
