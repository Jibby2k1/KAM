"""Plot ordinary loss, copy dose, probability movement and the matched sham."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import AGES, ARMS, DOSES

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("summary",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
result=json.loads(args.summary.read_text())["held"]
labels={"ordinary":"Memory-free", "flat":"Flat memory", "grouped":"Grouped memory"}
colors={"ordinary":"#685b7f", "flat":"#ad553b", "grouped":"#176c85"}
fig,axes=plt.subplots(2,2,figsize=(11.3,7.2),layout="constrained")
fig.suptitle("What happens when one earlier text record is copied?",x=.02,ha="left",weight="bold")

for arm in ARMS:
    curve=[result[str(age)]["pg19"]["1"]["all"][arm]["nll"] for age in AGES]
    axes[0,0].plot(AGES,curve,marker="o",color=colors[arm],label=labels[arm])
axes[0,0].set(title="Untouched PG-19 book text",xlabel="Training updates",xticks=AGES,
              ylabel="Next-byte log loss (nats)")
axes[0,0].legend(frameon=False)

final=result[str(AGES[-1])]["pg19"]
flat=np.array([final[str(d)]["conflict"]["flat"]["nll"] for d in DOSES])
grouped=np.array([final[str(d)]["conflict"]["grouped"]["nll"] for d in DOSES])
baseline=np.array([final[str(d)]["conflict"]["ordinary"]["nll"] for d in DOSES])
for a,curve in (("ordinary",baseline),("flat",flat),("grouped",grouped)):
    axes[0,1].plot(DOSES,curve,marker="o",color=colors[a],label=labels[a])
axes[0,1].set(title="When the cache proposes different bytes",
              xlabel="Instances of the same record",ylabel="Next-byte log loss (nats)")
axes[0,1].set_xscale("log",base=2)
axes[0,1].set_xticks(DOSES,labels=DOSES)

for a in ARMS:
    axes[1,0].plot(DOSES,[100*final[str(d)]["conflict"][a]["mean_tv"] for d in DOSES],
                   marker="o",color=colors[a],label=labels[a],ls="--" if a=="ordinary" else "-")
axes[1,0].plot(DOSES,[100*final[str(d)]["unanimous"]["flat"]["mean_tv"] for d in DOSES],
               marker="s",color=".3",ls=":",label="Flat memory, same candidate byte")
axes[1,0].set(title="How far the prediction moves",xlabel="Instances of the same record",
              ylabel="Total variation (percentage points)")
axes[1,0].set_xscale("log",base=2)
axes[1,0].set_xticks(DOSES,labels=DOSES)
axes[1,0].legend(frameon=False,fontsize=8)

ax=axes[1,1]
kinds=["helpful","misleading","unanimous"]
parts=[final["16"][name]["flat_copy_penalty"] for name in kinds]
for i,stat in enumerate(parts):
    v=stat["gain"]
    lo,hi=stat["group_95"]
    ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],color=colors["flat"],fmt="o",capsize=3)
ax.axvline(0,color=".5",lw=1)
ax.set(title="Flat memory after 16 copies",xlabel="Change in next-byte log loss (nats)",
       yticks=range(3),yticklabels=["Copied byte matches target","Copied byte differs","Cache values all agree"])
ax.invert_yaxis()
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.15)
fig.savefig(args.output,dpi=200,facecolor="white")
