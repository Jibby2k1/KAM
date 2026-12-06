"""Plot likelihood differences, attainable oracle gain, and available-tail calibration."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result, cap, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    names = ("Economics / philosophy", "UK minutes", "Pooled books")
    arms = (("geometry", "Prefix geometry", "#265d8d"),
            ("lexical", "Age and depth", "#257964"),
            ("within_row_sham", "Within-row shuffle", "#a35c46"),
            ("within_document_sham", "Within-document shuffle", "#766781"))
    for i, (key, legend, color) in enumerate(arms):
        a = [result["contrasts"][p][f"{key}_over_fixed"] for p in ("dev","england","books")]
        val = np.array([v["gain"] for v in a])*1000
        ci = np.array([v["ci95"] for v in a]).T*1000
        ax[0].errorbar(val, np.arange(3)+(i-1.5)*.14, xerr=np.abs(ci-val), fmt="o",
                       label=legend,color=color, capsize=2)
    ax[0].axvline(0,color=".5",lw=1)
    ax[0].axvline(.25,color=".2",ls=":",lw=1)
    ax[0].set_yticks(range(3), names)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("NLL gain (millinats/subword)")
    ax[0].set_title("How much the ranker learns")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")

    keys = ("dev", "england", "vanloon", "washington")
    for i,(key,label,color) in enumerate((("2.0","Bounded oracle","#257964"),
                                         ("unbounded","Unrestricted oracle","#b6c8c2"))):
        ax[1].bar(np.arange(4)+(i-.5)*.33,[cap[k][key]*1000 for k in keys],
                  width=.31,label=label,color=color)
    ax[1].set_xticks(range(4), ("Dev","UK minutes","Van Loon","Washington"),rotation=16)
    ax[1].set_ylabel("NLL gain (millinats/subword)")
    ax[1].set_title("How much the same records could help")
    ax[1].legend(frameon=False,fontsize=8)

    ax[2].plot([0,1],[0,1],":",color=".4",lw=1)
    dev = result["panels"]["dev"]["arms"]
    for a,label,color in (("fixed","Original read","#6f756e"),arms[0]):
        bins = dev[a]["bins"]
        vals = [b["accuracy"] for b in bins]
        n = np.array([b["n"] for b in bins])
        ax[2].plot([b["confidence"] for b in bins],vals,color=color,alpha=.6,lw=1)
        ax[2].scatter([b["confidence"] for b in bins],vals,s=12+55*n/n.max(),
                      color=color,label=label,edgecolor="white",linewidth=.4)
    ax[2].set(xlim=(.15,1.0),ylim=(.15,1.0),xlabel="Mean reported top-successor probability",
              ylabel="Top-successor accuracy",title="Calibration when the answer is available")
    ax[2].legend(frameon=False,fontsize=8,loc="upper left")
    for axis in ax:
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",color=".9",lw=.6,zorder=0)
    fig.savefig(path,dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("cap")
    p.add_argument("plot")
    a = p.parse_args()
    with open(a.results) as f, open(a.cap) as g:
        plot(json.load(f),json.load(g),a.plot)
