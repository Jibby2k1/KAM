"""Plot the matched pilot, including one held episode's measured hidden states."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

NAMES = {"dot": "Widened dot", "kam": "KAM", "gru": "GRU"}
COLORS = {"dot": "#566ba0", "kam": "#c45128", "gru": "#007d87"}
INK = "#182e43"


def plot(data, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.9))
    fig.subplots_adjust(top=.82, bottom=.13, left=.075, right=.96, hspace=.52, wspace=.36)
    fig.text(.07, .96, "Learning to predict when the rule can change", weight="bold", color=INK, fontsize=18, va="top")
    fig.text(.07, .911, "From-scratch next-token training on generated causal sequences. Every arm sees the same 73,728 targets per fit.",
             fontsize=9.6, color="#586b80", va="top")
    colors = [COLORS[a] for a in data["arms"]]
    for arm in data["arms"]:
        paths = np.asarray([[v["arms"][arm]["checkpoints"][str(age)]["held"]["expected"]
                             for age in data["ages"]] for v in data["fit"].values()])
        axes[0,0].plot(data["ages"], paths.mean(0), color=COLORS[arm], marker="o", label=NAMES[arm], lw=1.8)
        axes[0,0].fill_between(data["ages"], paths.min(0), paths.max(0), color=COLORS[arm], alpha=.12, lw=0)
    axes[0,0].set(title="Learning on held sequences", xlabel="Updates", ylabel="Expected NLL (nats / token)")
    axes[0,0].legend(frameon=False, fontsize=8)
    for ax, panel, title in zip(axes[0,1:], ("held","shift"), ("Fresh sequences, same rule family","Longer sequences, sharper rules"), strict=True):
        heights = [np.mean([fit["arms"][a]["checkpoints"]["96"][panel]["expected"]
                           for fit in data["fit"].values()]) for a in data["arms"]]
        floor=min(data["oracle"][panel]-.025,min(heights)-.025)
        ax.scatter(range(3),heights,c=colors,s=42,zorder=3)
        for i,h in enumerate(heights):
            ax.text(i,h+.012,f"{h:.3f}",ha="center",fontsize=8,color=INK)
        ax.axhline(data["oracle"][panel], color="#6b7784", lw=1, ls="--",label="Prefix Bayes")
        ax.set(title=title, ylabel="Expected NLL (nats / token)", ylim=(floor,max(heights)+.06),
               xticks=range(3),xticklabels=[NAMES[a] for a in data["arms"]],xlim=(-.42,2.42))
        ax.legend(frameon=False,loc="lower right",fontsize=8)

    probs=np.asarray(data["visual"]["probability"][0])
    handles=[]
    for ax, arm in zip(axes[1],data["arms"],strict=True):
        item=data["visual"]["arms"][arm]
        points=np.asarray(item["coordinates"][0])
        lc=LineCollection(np.stack((points[:-1],points[1:]),axis=1),cmap="viridis",norm=plt.Normalize(0,1),linewidth=1.6)
        lc.set_array(probs[1:])
        ax.add_collection(lc)
        handles.append(lc)
        ax.scatter(*points[0],s=31,c="#1e293b",marker="o",zorder=4)
        ax.scatter(*points[24],s=38,c="#db6643",marker="x",zorder=4)
        ax.scatter(*points[-1],s=31,c="#1e293b",marker="s",zorder=4)
        ax.autoscale()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(title=f"{NAMES[arm]} · {item['variance']:.0%} of variance shown", xlabel="First state projection",
               ylabel="Second state projection")
    fig.colorbar(handles[-1], ax=list(axes[1]),shrink=.78,fraction=.023,pad=.018,label="Bayes: switch has happened")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.07,.053,"Bottom: the same held episode in three model-specific views. Circle = start. Red cross = true switch. Square = final state.",
             fontsize=8.7,color="#586b80")
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + extension),dpi=170,
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(fig)

if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(json.loads(args.data.read_bytes()), args.output)
