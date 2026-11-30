"""Summarize paired evidence direction and first-decision latency."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("summary",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--blend",type=Path)
p.add_argument("--paired-only",type=Path)
a=p.parse_args()

def read(path):
    return json.loads(path.read_bytes())

s=read(a.summary)
fig, axes=plt.subplots(1,2,figsize=(9.5,4.15),layout="constrained")
probe=s["paired_evidence"]["tail-32-sufficiency"]["removed_minus_sham"]["positive_direction_with_half_ties"]
margin=s["paired_evidence"]["tail-32-margin"]["removed_minus_sham"]["positive_direction_with_half_ties"]
scores=[("Original margin",margin),("Joint evidence probe",probe)]
if a.blend:
    scores.append(("Margin + probe",read(a.blend)["edit_direction"]))
if a.paired_only:
    scores.append(("Paired-only probe",read(a.paired_only)["pair_direction"]))
ax=axes[0]
ax.axvline(50,color="#76818d",linestyle="--",linewidth=1)
ax.axvline(60,color="#b4bdc4",linestyle=":",linewidth=1)
for i,(label,point) in enumerate(scores):
    m=100*point["mean_delta"]
    lower,upper=[100*v for v in point["paired_paper_bootstrap95_given_seeds"]]
    ax.errorbar(m,i,xerr=np.array([[m-lower],[upper-m]]),fmt="o",capsize=3.5,color="#305c78")
ax.set_yticks(np.arange(len(scores)),[label for label,_ in scores])
ax.invert_yaxis()
ax.set_title("Response to evidence removal",loc="left",fontweight="bold")
ax.set_xlabel("Removed score above sham (%)")
ax.grid(axis="x",color="#e6ebef",linewidth=.7)
ax.set_axisbelow(True)
ax=axes[1]
names=("protected","tail-32","tail-32-sufficiency","flash")
labels=("Protected","32-query Flash","32-query + probe","Full Flash")
first=[s["modes"][k]["latency"]["first_seconds"] for k in names]
for i,(label,timing) in enumerate(zip(labels,first,strict=True)):
    med,p95=1000*timing["p50"],1000*timing["p95"]
    ax.hlines(i,med,p95,color="#8aa4b6",linewidth=2)
    ax.scatter([med,p95],[i,i],color=["#305c78","#8aa4b6"],s=28)
ax.set_yticks(np.arange(len(labels)),labels)
ax.invert_yaxis()
ax.set_title("First-decision latency",loc="left",fontweight="bold")
ax.set_xlabel("Batch latency p50 to p95 (ms)")
ax.grid(axis="x",color="#e6ebef",linewidth=.7)
ax.set_axisbelow(True)
for ax in axes:
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
fig.savefig(a.output,dpi=180)
