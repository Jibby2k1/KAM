"""Draw checkpoint and held-out metrics from the registered aggregate."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
COLORS = {"narrow":"#706b82","wide":"#bb7445","warm_to_narrow":"#106766"}
NAMES = {"narrow":"Fixed narrow","wide":"Fixed wide","warm_to_narrow":"Broad → narrow"}


def render(output):
    result=json.loads((HERE/"aggregate.json").read_bytes())["arms"]
    fig,(learn,held)=plt.subplots(1,2,figsize=(10.2,3.6),layout="constrained",
                                gridspec_kw={"width_ratios":[1.43,1]})
    fig.patch.set_facecolor("#fbfaf7")
    for a in (learn,held):
        a.set_facecolor("#fbfaf7")
        a.spines[["top","right"]].set_visible(False)
        a.spines[["left","bottom"]].set_color("#95918e")
        a.tick_params(colors="#3b3742",labelsize=9)
    for key,name in NAMES.items():
        curve=result[key]["learning"]
        updates=sorted(map(int,curve))
        exact=[curve[str(step)]["known"]["exact_hard_address"] for step in updates]
        learn.plot(updates,exact,marker="o",ms=3.8,lw=1.9,color=COLORS[key],label=name)
    learn.set(title="Known codes during fitting",xlabel="Adam updates",ylabel="Exact hard address")
    learn.set_ylim(0,1.04)
    learn.set_xticks([0,256,512,768,1024])
    learn.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    learn.grid(axis="y",alpha=.20)
    learn.legend(frameon=False,fontsize=8,loc="upper left")

    names=[*NAMES.values(),"Direct estimator"]
    values=[result[k]["test"]["all_addresses_exact"] for k in NAMES]
    values += [result["rectangle_baseline"]["all_eight_exact"]]
    levels=list(range(len(names)))
    held.barh(levels,values,color=[*COLORS.values(),"#303941"],height=.52)
    for row,val in zip(levels,values,strict=True):
        count=round(96*val)
        held.text(val+.02,row,f"{count}/96",va="center",color="#302b34",fontsize=9)
    held.set(title="All eight unseen addresses",xlabel="Fraction of streams exact")
    held.set_yticks(levels,names)
    held.set_xlim(0,1.16)
    held.set_xticks([0,.25,.5,.75,1])
    held.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    held.invert_yaxis()
    fig.savefig(output,dpi=175,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    render(p.parse_args().output)
