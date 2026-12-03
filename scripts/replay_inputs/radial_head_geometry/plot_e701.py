"""Plot label-free test head geometry and show the independently chosen sites."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument("--aggregate",type=Path,default=here/"aggregate.safe.json")
    parser.add_argument("--selection",type=Path,default=here/"SITE_SELECTION_E703.safe.json")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    slots=json.loads(args.aggregate.read_text())["slots"]
    picked=json.loads(args.selection.read_text())["sites"]
    seeds=sorted({x["seed"] for x in slots})
    axes=[f"B{block}H{head}" for block in range(2) for head in range(4)]
    fig, charts=plt.subplots(2,1,figsize=(9.2,5.1),layout="constrained")
    for plot,key,title,palette,units,fmt in (
        (charts[0],"fixed_key_forward_kl","Median forward KL after the same-key refit","viridis",1,".1e"),
        (charts[1],"calibration_relative_post_ov_rms","Median residual write as a share of stock (%)","cividis",100,".3g"),
    ):
        grid=np.empty((len(seeds),len(axes)))
        for item in slots:
            i=seeds.index(item["seed"])
            j=item["block"]*4+item["head"]
            grid[i,j]=item["assessment"]["quantiles"][key]["median"]*units
        normal=LogNorm(vmin=grid.min(),vmax=grid.max())
        heat=plot.imshow(grid,aspect="auto",norm=normal,cmap=palette)
        for i,j in np.ndindex(grid.shape):
            shade=heat.cmap(normal(grid[i,j]))[:3]
            ink="black" if np.dot(shade,[.2126,.7152,.0722])>.49 else "white"
            plot.text(j,i,format(grid[i,j],fmt),color=ink,ha="center",va="center",fontsize=9)
        for entry in picked:
            i=seeds.index(entry["seed"])
            j=entry["block"]*4+entry["head"]
            plot.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor="#e24a68",linewidth=2))
        plot.axvline(3.5,color="white",linewidth=2)
        plot.set_xticks(range(len(axes)),axes)
        plot.set_yticks(range(len(seeds)),seeds)
        plot.set_title(title,loc="left",weight="bold")
        plot.tick_params(length=0)
        for spine in plot.spines.values():
            spine.set_visible(False)
    fig.savefig(args.output,dpi=176,facecolor="white",metadata={"Software":"KAM all-head geometry replay"})


if __name__=="__main__":
    main()
