#!/usr/bin/env python3
"""Plot sampled GPU concurrency and cumulative settled task receipts."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


def render(source, destination):
    data=json.loads(source.read_bytes())
    cutoff=datetime.fromisoformat(data["deadline"])
    history=data["allocation_samples"]["timeline"]
    time=[datetime.fromisoformat(r["time"]) for r in history]
    observed=[r["total_campaign"] for r in history]
    workers=np.asarray([[r[k] for r in history] for k in ("campaign_bala","campaign_uf_dsi","campaign_uf_sps")])
    assert np.array_equal(workers.sum(axis=0),observed)
    receipts=data["completed_gpu_task_receipts"]
    ended=sorted(datetime.fromisoformat(r["ended"]) for r in receipts)
    assert ended[-1]<=cutoff and len(ended)==data["counts"]["completed"]
    start=min(time[0],min(datetime.fromisoformat(r["started"]) for r in receipts))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.facecolor":"#f5f7fa","figure.facecolor":"white"})
    fig,(upper,lower)=plt.subplots(2,1,figsize=(10.4,5.3),sharex=True,layout="constrained",
                                  gridspec_kw={"height_ratios":[1.15,1]})
    colors=["#a16236","#224f76","#417f69"]
    upper.stackplot(time,workers,step="post",colors=colors,labels=("Bala","UF-DSI","UF-SPS"))
    p=data["allocation_samples"]["max_campaign_gpu_workers"]
    instant=datetime.fromisoformat(data["allocation_samples"]["peak_sample_time"])
    upper.plot(instant,p,"o",color="#1b3044",markersize=4)
    upper.annotate(f"Peak {p} GPUs",(instant,p),xytext=(4,7),textcoords="offset points")
    upper.set(ylabel="Allocated campaign GPUs",ylim=(0,p+1.8))
    upper.yaxis.get_major_locator().set_params(integer=True)
    upper.legend(ncol=3,loc="upper left",frameon=False)
    lower.step([start,*ended,cutoff],[0,*range(1,len(ended)+1),len(ended)],
               where="post",color="#224f76",linewidth=2)
    lower.set(ylabel="Completed GPU tasks",xlabel="Local time (Eastern)",xlim=(start,cutoff),ylim=(0,1.11*len(ended)))
    lower.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5,maxticks=11))
    lower.xaxis.set_major_formatter(mdates.DateFormatter("%I:%M %p",tz=cutoff.tzinfo))
    for ax in (upper,lower):
        ax.grid(axis="y",color="#d5dce5",linewidth=.7)
        ax.set_axisbelow(True)
    fig.suptitle("HiPerGator evidence-supervision campaign",fontsize=14,fontweight="bold")
    fig.savefig(destination,dpi=175)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("image",type=Path)
    a=p.parse_args()
    render(a.ledger,a.image)
