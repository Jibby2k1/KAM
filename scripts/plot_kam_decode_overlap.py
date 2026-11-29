#!/usr/bin/env python3
"""Plot the controlled support-switch distribution from the signed numeric archive."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(source, destination):
    contents = json.loads(gzip.decompress(source.read_bytes()))
    reports = [json.loads(text) for text in contents.values()]
    rows = [entry for case in reports for entry in case["results"]["layers"].values()]
    tv = np.concatenate([row["probability_tv"] for row in rows])
    change = np.concatenate([row["read_error_l2"] for row in rows])
    bound = np.concatenate([row["read_bound_l2"] for row in rows])
    assert len(tv) == 36928 and np.all(change <= bound + 2e-10)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.facecolor": "#f5f7fa", "figure.facecolor": "white"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    x = np.sort(tv.clip(1e-6, 1.))
    y = 100 * (1 - np.arange(len(x)) / len(x))
    left.plot(100*x, y, color="#174c75", linewidth=2.1)
    left.set(xscale="log", yscale="log", xlabel="Attention probability change (TV, %)",
             ylabel="Switched rows at or above threshold (%)",
             title="Most switches change little attention mass")
    left.set_xlim(.001,100)
    left.grid(which="major", color="#d5dce5", linewidth=.7)
    med, high = np.quantile(tv, [.5,.95])
    left.scatter(100*np.array([med,high]),[50,5],color="#b35430",zorder=3,s=27)
    left.annotate(f"Median {100*med:.2f}%",(100*med,50),xytext=(5,9),textcoords="offset points")
    left.annotate(f"95th perc. {100*high:.2f}%",(100*high,5),xytext=(8,3),textcoords="offset points")
    right.scatter(bound.clip(1e-7),change.clip(1e-7),s=4,alpha=.1,color="#174c75",edgecolors="none",rasterized=True)
    right.plot([1e-5,20],[1e-5,20],"--",color="#b35430",linewidth=1.5,label="Exact upper bound")
    right.set(xscale="log",yscale="log",xlabel="Lean upper bound on read change (L2)",
              ylabel="Observed fixed-input read change (L2)",
              title="All measured reads satisfy the bound")
    right.set(xlim=(1e-5,20),ylim=(1e-5,20))
    right.grid(which="major", color="#d5dce5", linewidth=.7)
    right.legend(loc="upper left",frameon=False)
    fig.suptitle("Protected cache · 36,928 switched head-query rows",fontsize=14,fontweight="semibold")
    fig.savefig(destination,dpi=175)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(a.receipts,a.output)
