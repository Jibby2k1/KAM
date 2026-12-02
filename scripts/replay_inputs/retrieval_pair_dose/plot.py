"""Render the fixed E420 dose curves from the verified aggregate."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    result=Path(sys.argv[1])
    out=Path(sys.argv[2])
    data=json.loads(result.read_text())
    first=data["first_all_seed_full_design_rank_dose"]
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.2),sharex=True,sharey=True)
    pens={"factorized":("#175872","o","Rank-three fit"),"full":("#c14f28","s","Full-width fit")}
    for ax,(metric,title) in zip(axes,(("strict_both_orders","Both candidate orders correct"),
                                    ("complete_query","All six held pairs correct")),strict=True):
        for method,(color,marker,label) in pens.items():
            points=data["curves"]["cross"][method]["doses"]
            x=sorted(map(int,points))
            ax.plot(x,[100*points[str(k)][metric] for k in x],label=label,color=color,
                    marker=marker,linewidth=2.2,markersize=5,clip_on=False,zorder=3)
        ax.axvline(first,ls=(0,(3,3)),lw=1.,color="#83959b",zorder=1)
        if metric=="strict_both_orders":
            ax.axhline(50.,lw=.7,color="#adb8b9",zorder=1)
        ax.set_title(title,fontsize=11,color="#153339",loc="left",pad=11)
        ax.set_xticks(x)
        ax.set_ylim(0,102)
        ax.set_yticks([0,20,40,60,80,100])
        ax.grid(axis="y",lw=.6,color="#e1ebeb")
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom","left"):
            ax.spines[side].set_color("#9fb1b4")
        ax.tick_params(color="#9fb1b4",labelcolor="#41595d",labelsize=9)
        ax.set_xlabel("Cross-type training pairs per query",fontsize=9,color="#41595d")
    axes[0].set_ylabel("Held cross-type accuracy (%)",fontsize=9,color="#41595d")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.97,.93),ncols=2,frameon=False,fontsize=9)
    fig.text(.079,.941,"Held ranking improves beyond full design rank",fontsize=15,weight="bold",color="#153339")
    fig.text(.079,.053,"Dashed line marks the first full-rank dose. Five paired seeds and two teacher gauges.",
             fontsize=9,color="#41595d")
    fig.subplots_adjust(left=.083,right=.967,bottom=.20,top=.777,wspace=.16)
    fig.savefig(out,dpi=180,facecolor="#ffffff",metadata={"Title":"E420 held ranking across cross-type exposure"})
    plt.close(fig)


if __name__=="__main__":
    main()
