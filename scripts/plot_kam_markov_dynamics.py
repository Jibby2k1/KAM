#!/usr/bin/env python3
"""Render paired Markov training and centered-covariance trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAGE, INK, MUTED, GRID = "#fbfaf7", "#1c2833", "#506576", "#d8e3e8"
ARMS = (("T0", "Decoder only", "#243e55", (0,(4,2))),
        ("T1", "Wider decoder", "#8c502e", "-"),
        ("K1", "Learned support bank", "#176d68", "-"))


def draw(curve, geometry, output):
    history = json.loads(curve.read_bytes())
    causal = json.loads(geometry.read_bytes())
    assert history["protocol"] == "kam-ld04-markov-trajectory-v1" and causal["frozen_cases"] == 512
    fig, axes = plt.subplots(1,2,figsize=(10.2,4.5),facecolor=PAGE)
    fig.subplots_adjust(left=.105,right=.95,bottom=.23,top=.72,wspace=.29)
    fig.text(.065,.92,"The paired learning curves nearly overlap",weight="bold",fontsize=19,color=INK)
    fig.text(.065,.85,"64-token Markov episodes · Three matched fit seeds",fontsize=10,color=MUTED)
    for ax,title in zip(axes,("Predictive KL from exact posterior","Final-block covariance effective rank"),strict=True):
        ax.set_title(title,fontsize=10.5,weight="bold",loc="left",color=INK,pad=12)
        ax.set_facecolor(PAGE)
        ax.set_xscale("symlog",linthresh=16,base=2)
        ax.set_xlim(0,1024)
        ax.set_xticks((0,16,64,256,1024),("0","16","64","256","1,024"))
        ax.grid(color=GRID,linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5,labelsize=8.5,colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Optimization updates",fontsize=8.5,color=MUTED,labelpad=8)
    for key,label,color,style in ARMS:
        all_runs=[r["validation"] for name,r in history["by_run"].items() if name.split("-")[1] == key]
        x=[p["step"] for p in all_runs[0]]
        y=np.asarray([[p["validation"]["64"]["model"]["kl_mean"] for p in win] for win in all_runs])
        axes[0].plot(x,y.mean(axis=0),color=color,linestyle=style,label=label,
                     linewidth=1.5 if key != "K1" else 3.0,zorder=3 if key=="T0" else 2)
        suite=causal["observations"][key]
        times=sorted(map(int,suite))
        label_site=("1/after@64" if key=="K1" else "1/before@64")
        rank=[np.mean([q[label_site]["effective_rank"] for q in suite[str(t)]["features"]]) for t in times]
        axes[1].plot(times,rank,color=color,linestyle=style,linewidth=1.5 if key != "K1" else 3.,
                     zorder=3 if key=="T0" else 2)
    cold=all_runs[0][0]["validation"]["64"]["laplace"]["kl_mean"]
    axes[0].axhline(cold,color=MUTED,linestyle=(0,(1,2)),linewidth=1.3,label="Laplace bigram")
    axes[0].set_ylim(0,.78)
    axes[0].set_ylabel("Nats, lower is better",fontsize=8.3,color=MUTED)
    axes[1].set_ylim(5,18.6)
    axes[1].set_ylabel("Effective dimensions",fontsize=8.3,color=MUTED)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower left",bbox_to_anchor=(.085,.063),frameon=False,ncols=4,
               fontsize=8.8,labelcolor=INK,handlelength=2.2)
    fig.savefig(output,dpi=160,facecolor=PAGE)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("trajectory","geometry","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    draw(a.trajectory,a.geometry,a.output)
