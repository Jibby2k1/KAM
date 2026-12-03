"""Compare the joint write and logit reproduction rates from pooled E739 receipts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "scripts" / "replay_inputs" / "finite_affine_write_shadow"
ARMS = ("tangent", "finite_1x", "finite_4x")
LABELS = ("Tangent fit", "Finite fit · same budget", "Finite fit · 4× budget")
CORPORA = (("TinyStories", "tinystories.safe.json", "#126b69", -.19),
           ("WikiText", "wikitext.safe.json", "#a04938", +.19))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#192e38",
                         "axes.edgecolor": "#b8c4c7", "xtick.color": "#344c56", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.6, 3.15))
    fig.subplots_adjust(left=.26, right=.94, top=.84, bottom=.20)
    ax.set_facecolor("#f8fafb")
    ax.set_axisbelow(True)
    ax.set_xlim(0,85)
    ax.set_ylim(-.5,2.55)
    ax.set_yticks((0,1,2),LABELS,color="#344c56")
    ax.invert_yaxis()
    ax.spines[["left","top","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.set_xticks((0,20,40,60,80))
    ax.grid(axis="x",color="#e2e8eb")
    ax.set_xlabel("Views with both the write and terminal logits within tolerance (%)",labelpad=8)
    for name,file,color,offset in CORPORA:
        rows=json.loads((SOURCE/file).read_text())["metrics"]["physical"]["all"]
        rates=[100*rows[arm]["joint_rate"] for arm in ARMS]
        ys=[i+offset for i in range(3)]
        ax.barh(ys,rates, height=.27, color=color, label=name)
        for y,rate in zip(ys,rates,strict=True):
            ax.text(rate+1.05,y,f"{rate:.1f}%", color=color, va="center", fontsize=8.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.03), frameon=False, ncol=2, borderaxespad=0)
    fig.savefig(HERE/"finite-affine-write-budgets.pdf",
                metadata={"Title":"Native affine write matching by score budget",
                          "Creator":"KAM experiment replay","CreationDate":None,"ModDate":None})
    fig.savefig(ROOT/"docs"/"demo"/"media"/"finite-affine-write-budgets.png",dpi=450,
                metadata={"Software":"KAM experiment replay"})


if __name__=="__main__":
    main()
