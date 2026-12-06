"""Audit and visualize fixed-window geometry trajectories from sealed checkpoints."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fit_address import AGES, ARMS, SEEDS, read, sha, write

INK = "#26394a"
BACKGROUND = "#f6f8f6"
COLORS = {"nll": "#526d88", "correct": "#147e73", "rotated": "#a65532"}
GEOMETRY_FIELDS = (
    "full_validation_nll", "full_validation_recovery", "strict_topk_support",
    "centered_score_cosine", "margin_quantiles",
)


def inspect(root, here):
    seal = read(root / "FIT_SEAL.json")
    digest = sha(root / "FIT_SEAL.json")
    code = sha(here / "trace_geometry.py")
    data = {}
    copies = 0
    for arm in ARMS:
        data[arm] = {}
        for seed in SEEDS:
            pair = f"{arm}-{seed}"
            gpu = root / "hpg-trace" / "geometry" / f"{pair}.json"
            cpu = root / "geometry" / f"{pair}.json"
            p = gpu if gpu.is_file() else cpu
            j = read(p)
            assert j["arm"] == arm and j["seed"] == seed
            assert j["seal"] == digest and j["validation"] == seal["inputs"]["validation"]
            assert j["code"] == code and j["windows"] == 64
            rows = j["points"]
            assert tuple(x["step"] for x in rows) == AGES
            fit = read(root / "fits" / pair / "RECEIPT.json")
            for point, prior in zip(rows, fit["trajectory"], strict=True):
                assert point["eligible"] >= point["finite_margin"] > 0
                assert point["full_validation_nll"] == prior["nll"]
                assert point["full_validation_recovery"] == prior["recovered"] / prior["eligible"]
            if gpu.is_file() and cpu.is_file():
                reference = read(cpu)
                copies += 1
                for a,b in zip(rows,reference["points"],strict=True):
                    for k in GEOMETRY_FIELDS:
                        tolerance = 5e-6 if k == "margin_quantiles" else 1e-6
                        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=tolerance)
                    for side in ("query","key"):
                        np.testing.assert_allclose(a[side]["singular_values"],b[side]["singular_values"],
                                                   rtol=0,atol=1e-10)
            data[arm][str(seed)] = dict(platform="HPG GPU" if p == gpu else "local CPU",
                                        receipt=sha(p),points=rows)
    return dict(seal=digest, cross_device_verified=copies, scores=data)


def plot(d, output):
    fig, axes = plt.subplots(2,2,figsize=(10.8,7),sharex=True,sharey="row",facecolor=BACKGROUND)
    fig.subplots_adjust(left=.12,right=.96,top=.81,bottom=.16,wspace=.17,hspace=.27)
    fig.text(.075,.935,"How the retrieval boundary moves during training",weight="bold",fontsize=19,color=INK)
    fig.text(.075,.873,"Frozen SmolLM2 · identical validation candidates · mean and range across three seeds",
             fontsize=11,color="#4a6471")
    x = np.arange(len(AGES))
    for column, geometry in enumerate(("dot","product")):
        for label,color in COLORS.items():
            rows = [d["scores"][f"{geometry}-{label}"][str(s)]["points"] for s in SEEDS]
            margin = np.array([[p["margin_quantiles"][1] for p in row] for row in rows])
            drift = np.array([[1-p["centered_score_cosine"] for p in row] for row in rows])
            for ax, values in zip(axes[:,column],(margin-margin[:,:1],drift),strict=True):
                ax.fill_between(x,values.min(0),values.max(0),alpha=.1,color=color)
                ax.plot(x,values.mean(0),color=color,lw=2,marker="o",markersize=3.5)
        axes[0,column].set_title(("Cosine","Cosine + squared-coordinate term")[column],
                                 weight="bold",loc="left",color=INK)
    axes[0,0].set_ylabel("Change in median ranking margin",color=INK)
    axes[1,0].set_ylabel("Score drift from initialization",color=INK)
    for ax in axes.flat:
        ax.set_facecolor(BACKGROUND)
        ax.axhline(0,color="#859796",linewidth=.8)
        ax.grid(axis="y",color="#dce6e2",linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xticks(x,labels=[str(v) for v in AGES])
    for ax in axes[1]:
        ax.set_xlabel("Training step (checkpoints equally spaced)",color=INK)
    fig.legend(handles=[Line2D([],[],color=c,marker="o",label=label)
                        for c,label in zip(COLORS.values(),("Ordinary NLL","Correct labels","Rotated labels"),strict=True)],
               frameon=False,loc="lower center",bbox_to_anchor=(.5,.034),ncols=3)
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    result=inspect(args.root,Path(__file__).parent)
    plot(result,args.destination/"frozen-score-geometry.png")
    write(args.destination/"score-geometry.json",result)
