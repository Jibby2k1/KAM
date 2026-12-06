"""Compare the two separately dated Transport cohorts with paired intervals."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = (("likelihood", "Intact likelihood", "Gain (nats/token)", 1.),
           ("eligible_recovery", "Correct-token recovery", "Gain (percentage points)", 100.),
           ("geometric_read", "Added geometric read", "Gain (nats/token)", 1.))
PANELS = [(year,width) for year in (2022,2026) for width in (192,288)]


def plot(summary, dest):
    report=summary["data"]
    fig, axes=plt.subplots(1,3,figsize=(11.5,4),layout="constrained",sharey=True)
    y=np.arange(len(PANELS))
    for axis,(key,title,unit,scale) in zip(axes,METRICS,strict=True):
        axis.axvline(0,ls="--",color="#888b8e",linewidth=1)
        for i,(control,label,color) in enumerate((
            ("dot","NLL-only dot","#1b6e74"),
            ("sham","Shifted labels","#ac6242"),
        )):
            rows=[report[f"transport_{year}"][str(w)]["contrasts"][control][key] for year,w in PANELS]
            means=np.asarray([x["mean"] for x in rows])*scale
            lo,hi=np.asarray([x["source_seed_ci"] for x in rows]).T*scale
            offset=y+(i-.5)*.22
            axis.hlines(offset,lo,hi,color=color,linewidth=1.8)
            axis.scatter(means,offset,color=color,label=label,s=25,zorder=3)
        axis.set_yticks(y,[f"{year} · width {w}" for year,w in PANELS])
        axis.set_xlabel(unit)
        axis.set_title(title)
        axis.grid(axis="x",alpha=.2)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False)
    fig.suptitle("Correct address labels on held Transport reports",fontsize=16)
    fig.savefig(dest,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.destination)
