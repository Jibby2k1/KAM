"""Draw held gains, learning exposure, and the current-cache direction."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"distil":"#2a6292", "neo":"#a6643e"}
NAMES = {"distil":"DistilGPT-2", "neo":"GPT-Neo"}
COHORTS = ("press","books")
SCALES = ("Press conferences","Books")


def render(held, fit, dest):
    fig, axes = plt.subplots(2,2, figsize=(12.2,7.4), layout="constrained")
    ax, learning, geom, risk = axes.ravel()
    for order,(model, color) in enumerate(COLORS.items()):
        outcomes = held["summary"][model]
        fitted = fit["models"][model]
        y = [(outcomes[g]["estimated"]["learned"]["gain"]*1000) for g in COHORTS]
        bounds = np.array([outcomes[g]["estimated"]["learned"]["ci95"] for g in COHORTS]).T*1000
        ax.errorbar(np.arange(2) + (order-.5)*.20,y,yerr=np.abs(bounds-y),
                    fmt="o",capsize=3,color=color,label=NAMES[model])
        points = fitted["snapshots"]
        learning.plot([p["fraction"]*100 for p in points],
                      [p["dev_gain"]*1000 for p in points],"o-",color=color)
        for i, genre in enumerate(COHORTS):
            bins = outcomes[genre]["geometry"]["current_direction_l2"]
            geom.plot([p["mean"] for p in bins], [p["wide_minus_narrow"]*1000 for p in bins],
                      ("o-" if i==0 else "o--"), color=color, alpha=.85 if i==0 else .7)
            steps = outcomes[genre]["risk"]
            risk.plot([p["coverage"]*100 for p in steps],[p["total_gain"]*1000 for p in steps],
                      ("o-" if i==0 else "o--"), color=color, alpha=.85 if i==0 else .7)
    for panel in (ax,learning,geom,risk):
        panel.axhline(0,color=".68",lw=.8)
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",color=".92",lw=.5)
    ax.axhline(.25,color=".45",ls=":",lw=1)
    ax.set(xticks=(0,1),xticklabels=SCALES,ylabel="Gain vs. fixed wide (millinats/subword)",
           title="Does the learned selector transfer?")
    ax.legend(frameon=False,loc="best")
    learning.set(xlabel="Training targets used (%)",ylabel="Gain vs. fixed wide (millinats/subword)",
                 title="Development likelihood across training exposure")
    geom.set(xlabel="Mean length of current-cache displacement (L2)",
             ylabel="Fixed wide gain vs. narrow (millinats/subword)",title="When does changing the cache help?")
    risk.set(xlabel="Targets where selector applies (%)",ylabel="Population gain vs. fixed wide (millinats/subword)",
             title="Narrow-weight cutoffs chosen on dev")
    risk.plot([], [], "o-",color=".35",label="Press conferences")
    risk.plot([], [], "o--",color=".35",label="Books")
    risk.legend(frameon=False,loc="best")
    fig.savefig(dest,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("fit")
    p.add_argument("out")
    a=p.parse_args()
    with open(a.results) as r, open(a.fit) as f:
        render(json.load(r),json.load(f),a.out)
