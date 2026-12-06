"""Draw fixed coordinate trajectories and check full-space geometry."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot import ARMS

SEEDS = (220517,220531,220549)
AGES = (0,64,256,512,1024)
ORDER = ("wider_lexical","dot","silu","product")


def summarize(directory, order):
    data = {}
    seal, probe = set(), set()
    for arm in order:
        rows = [json.loads((directory/f"{seed}-{arm}.json").read_text()) for seed in SEEDS]
        for seed, row in zip(SEEDS, rows, strict=True):
            assert row["seed"] == seed and row["arm"] == arm
            seal.add(row["seal"])
            probe.add(row["probe"])
        assert set(rows[0]["ages"]) == {"key","query"}
        data[arm] = rows
    assert len(seal) == 1 and len(probe) == 1
    max_delta = max(abs(v) for rows in data.values() for r in rows
                    for t in r["raw_dimension_delta"].values() for v in t.values())
    assert max_delta <= .15, f"CPU/GPU raw dimension discrepancy {max_delta:.5f}"
    table = {}
    for arm, rows in data.items():
        for kind in ("query","key"):
            for mode in rows[0]["ages"][kind]:
                key = f"{arm}/{kind}/{mode}"
                table[key] = {}
                for step in AGES:
                    stats = [r["ages"][kind][mode][str(step)] for r in rows]
                    table[key][step] = {m: float(np.mean([r[m] for r in stats]))
                        for m in ("dimension","raw_dimension","resultant","alignment","two_fraction")}
                    for plane in ("final_plane","fitted_plane","random_plane"):
                        table[key][step][plane] = {m: float(np.mean([r[plane][m] for r in stats]))
                            for m in ("distance_correlation","neighbor_overlap")}
    return data, dict(max_raw_dimension_delta=max_delta, traces=table, seals=sorted(seal), protocols=sorted(probe))


def draw(data, table, out):
    fig, figax = plt.subplots(2, 3, figsize=(13.6,8.2), layout="constrained")
    shown_steps = (0,256,1024)
    color = {0:"#9eafba",256:"#d4823e",1024:"#12717a"}
    for i, kind in enumerate(("query","key")):
        plural = "queries" if kind == "query" else "keys"
        ax = figax[i,0]
        for arm in data:
            name, c = ARMS[arm]
            key = f"{arm}/{kind}/direction"
            y = [table[key][x]["dimension"] for x in AGES]
            ax.plot(AGES,y,label=name,color=c,marker="o",markersize=4,linewidth=2)
        ax.set(title=f"Effective dimension of unit {plural}",
               xlabel="Optimizer step",ylabel="Covariance dimension")
        ax.set_ylim(bottom=0)
        if i == 0:
            ax.legend(frameon=False,fontsize=9)
        shared_limit = 1.12*max(abs(z) for arm in ("wider_lexical","dot") for step in shown_steps
                                for pair in data[arm][1]["ages"][kind]["direction"][str(step)]["positions"]
                                for z in pair)
        for j, arm in enumerate(("wider_lexical","dot"),1):
            ax = figax[i,j]
            fixed = data[arm][1]["ages"][kind]["direction"]
            frames = np.array([fixed[str(step)]["positions"] for step in shown_steps])
            for track in frames[:,::9].transpose(1,0,2):
                ax.plot(track[:,0],track[:,1],color="#8798a8",alpha=.34,linewidth=.6,zorder=1)
            for step, projected in zip(shown_steps, frames, strict=True):
                ax.scatter(projected[:,0],projected[:,1],label=f"Step {step}",s=13,
                           color=color[step],alpha=.62 if step==1024 else .43)
            end = fixed["1024"]["final_plane"]
            name = ARMS[arm][0]
            ax.set(title=f"{name} {plural} · fixed final PCA",
                   xlabel="PC 1", ylabel="PC 2", xlim=(-shared_limit,shared_limit), ylim=(-shared_limit,shared_limit))
            ax.set_aspect("equal", adjustable="box")
            ax.text(.02,.02,f"Final view preserves {end['neighbor_overlap']:.0%} of 10-nearest neighbors",
                    transform=ax.transAxes,fontsize=8,color="#425668")
            if i==0 and j==2:
                ax.legend(frameon=False, loc="upper right", fontsize=8)
    for ax in figax.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("How the learned search directions change across checkpoints",
                 fontsize=19, fontweight="bold")
    fig.savefig(out, dpi=175, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("json", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--primary-pair-only", action="store_true")
    a = p.parse_args()
    order = ORDER[:2] if a.primary_pair_only else ORDER
    rows, summary = summarize(a.directory, order)
    draw(rows, summary["traces"], a.out)
    a.json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n")
