#!/usr/bin/env python3
"""Draw matched p50 and p95 cache timings from the signed research summaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#15253a"
MUTED = "#536983"
GRID = "#dfe7ee"
HYBRID = "#0b7074"
DENSE = "#4156a0"
REFERENCE = "#687686"


def panel(ax, title, details, rows, xmax, top):
    ax.set_xlim(0,xmax)
    ax.set_ylim(-.62,top+.73)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,linewidth=.8)
    ax.set_title(title,loc="left",fontsize=14,fontweight="bold",color=INK,pad=27)
    ax.text(0,1.032,details,transform=ax.transAxes,fontsize=9,color=MUTED,va="bottom")
    for offset,(label,p50,p95,description,color) in enumerate(rows):
        y = top-offset
        ax.plot((p50,p95),(y,y),color=color,linewidth=2.4,zorder=2,solid_capstyle="round")
        ax.scatter(p50,y,s=49,color=color,zorder=3,marker="o")
        ax.scatter(p95,y,s=55,edgecolor=color,facecolor="white",linewidth=1.5,zorder=3,marker="D")
        ax.text(xmax*.982,y+.25,description,color=MUTED,ha="right",va="center",fontsize=8)
    positions = [top-i for i in range(len(rows))]
    ax.set_yticks(positions,[row[0] for row in rows],fontsize=9)
    ax.set_xlabel("Batch completion time (seconds)",fontsize=9,color=MUTED)
    ax.tick_params(axis="both",length=0,pad=8,colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main(qasper,nq,out):
    qp,nqp = (json.loads(path.read_text()) for path in (qasper,nq))
    q_rows = []
    for key,label,color in (
        ("uncached","Uncached",REFERENCE),
        ("verified","Verified, ordinary repair",DENSE),
        ("retried","Verified, cached retry",HYBRID),
    ):
        arm = qp["arms"][key]
        p50,p95 = arm["generation_p50_p95"]
        q_rows.append((label,p50,p95,f'{arm["exact_outputs"]}/{qp["presentations"]} exact',color))
    n_rows = []
    for key,label,color in (
        ("tail-32-cached","Tail 32 with KV",HYBRID),
        ("flash-cached","Full Flash with KV",DENSE),
        ("tail-32-retried","Verified tail 32",HYBRID),
        ("flash-retried","Verified full Flash",DENSE),
    ):
        arm = nqp["cells"][key]
        p50,p95 = arm["time"]["generation_seconds"]
        n_rows.append((label,p50,p95,f'{arm["exact_outputs"]}/{nqp["presentations"]} exact',color))
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.titleweight":"bold"})
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.1))
    fig.set_facecolor("white")
    fig.subplots_adjust(left=.17,right=.974,bottom=.19,top=.73,wspace=.44)
    fig.text(.046,.92,"KV reuse and the cost of exact output verification",
             color=INK,fontsize=20,fontweight="bold")
    fig.text(.046,.851,"HiPerGator RTX PRO 6000  •  four requests per batch  •  three frozen checkpoints",
             color=MUTED,fontsize=10)
    panel(axes[0],"QASPER at 4K–8K","Same 32-query reader across all three cache policies",q_rows,43,2)
    panel(axes[1],"Natural Questions","Both readers get the same cache and verifier",n_rows,4,3)
    legend=[Line2D([0],[0],marker="o",color=INK,linestyle="none",label="Median (p50)",markersize=6),
            Line2D([0],[0],marker="D",color=INK,markerfacecolor="white",linestyle="none",label="p95",markersize=6)]
    fig.legend(handles=legend,loc="lower left",bbox_to_anchor=(.047,.077),frameon=False,ncol=2,
               fontsize=9,labelcolor=INK)
    fig.text(.046,.048,"Exactness compares token sequences and lengths with each reader’s own uncached reference.",
             color=MUTED,fontsize=8.5)
    fig.savefig(out,dpi=250,facecolor="white",metadata={"Title":"KV reuse and exact output verification"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("qasper","nq","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.qasper,args.nq,args.output)
