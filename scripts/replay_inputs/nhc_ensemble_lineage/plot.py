"""Plot the natural lineage-held score contrasts and forecast calibration."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
data=json.loads((root/"held.json").read_text())
scores=data["scores"]
folds=data["folds"]
fig,axes=plt.subplots(1,3,figsize=(12.5,4.8),layout="constrained")
fig.suptitle("Does the family tree of eight storm tracks improve uncertainty estimates?",
             x=.01,ha="left",weight="bold")
color="#16677f"
other="#a05c3d"

ax=axes[0]
estimates=[(f"{fit.replace('+',' + ')}\n→ {' + '.join(x['held_pair'])}",x["gain"])
           for fit,rows in folds.items() for x in rows]
estimates.append(("All matched storms",scores["gain"]))
for i,(label,result) in enumerate(estimates):
    value=result["mean"]
    lo,hi=result["ci"]
    ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt="o",
                c=other if i==len(estimates)-1 else color,capsize=2.5)
ax.axvline(0,color=".5",lw=1)
ax.set(yticks=range(len(estimates)),yticklabels=[label for label,_ in estimates],
       title="Unseen family combinations",xlabel="Log-score gain (nats per case)")
ax.tick_params(axis="y",labelsize=8)
ax.invert_yaxis()

ax=axes[1]
regimes=["Pooled","Lineage"]
cov=[scores["control_cover"]["mean"],scores["joint_cover"]["mean"]]
ax.bar(regimes,np.array(cov)*100,color=[other,color],width=.57)
ax.axhline(80,color=".45",ls="--",lw=1.2,label="Nominal coverage")
for i,value in enumerate(cov):
    ax.text(i,100*value+1,f"{value:.1%}",ha="center")
ax.set(ylim=(0,100),title="80% forecast ellipses",ylabel="Storm-weighted coverage (%)")
ax.legend(frameon=False,loc="upper right",fontsize=8)

ax=axes[2]
delta=scores["exchange"]
point=delta["mean"]
lo,hi=delta["ci"]
ax.errorbar(point,0.,xerr=[[point-lo],[hi-point]],fmt="o",color=color,capsize=4)
ax.axvline(0,color=".45",ls="--",lw=1)
ax.set(title="Frozen lineage exchange",ylim=(-.5,.5),yticks=[],
       xlabel="Loss increase after shuffle (nats per case)",xlim=(-.01,.036))
ax.text(point,.18,f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]",ha="center",fontsize=10)

for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.15)
fig.savefig(root/"ensemble-lineage.png",dpi=180,facecolor="white")
