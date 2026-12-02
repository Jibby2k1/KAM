"""Render the fixed FinQA support/rival tradeoff from aggregate-only receipts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

def read(path):
    return json.loads(path.read_bytes())

def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("ranked", "hybrid", "diagnostics", "output"):
        parser.add_argument("--"+option,type=Path,required=True)
    args=parser.parse_args()
    ranked, hybrid, diagnostics = map(read,(args.ranked,args.hybrid,args.diagnostics))
    ordinary=ranked["ordinary"]["scores"]["complete@3"]
    twin=ranked["twin"]["scores"]
    follow=hybrid["twins_audit"]["scores"]
    values=np.asarray([
        [ordinary["frozen_cosine"]["pooled_mean"],hybrid["ordinary"]["scores"]["complete_at_3"][0],
          ordinary["true"]["pooled_mean"]],
        [twin["twin_strict_exclusive"]["frozen_cosine"]["pooled_mean"],follow["strict_exclusive_order"][0],
          twin["twin_strict_exclusive"]["true"]["pooled_mean"]],
        [twin["twin_strict_and_complete@3"]["frozen_cosine"]["pooled_mean"],
          follow["strict_and_native_complete_at_3"][0],twin["twin_strict_and_complete@3"]["true"]["pooled_mean"]],
    ])*100
    counts = np.asarray(diagnostics["twin_joint_transition_frozen_cosine_to_true"]["sum_matrix"],dtype=int)
    assert values.shape==(3,3) and counts.shape==(4,4) and counts.sum()==615
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":"#172334",
                         "axes.labelcolor":"#172334","xtick.color":"#34435a","ytick.color":"#34435a"})
    fig, (a,b)=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={"width_ratios":[1.4,1]},facecolor="#fbfcfe")
    fig.subplots_adjust(left=.19,right=.98,bottom=.2,top=.80,wspace=.48)
    fig.text(.06,.94,"FinQA evidence retrieval",fontsize=23,weight="bold",ha="left")
    fig.text(.062,.872,"Shortlist coverage, rival ordering, and fixed-pair transitions",fontsize=12,ha="left",color="#53647b")
    colors=("#657b96","#23688b","#b94935")
    labels=("Frozen cosine","Tuned hybrid","Learned rank 16")
    slots=np.arange(3)
    for i,(color,name) in enumerate(zip(colors,labels,strict=True)):
        ys=slots+(i-1)*.22
        bars=a.barh(ys,values[:,i],height=.18,color=color,label=name,left=0,zorder=3)
        for bar, value in zip(bars,values[:,i],strict=True):
            a.text(value+1.5,bar.get_y()+bar.get_height()/2,f"{value:.1f}",va="center",ha="left",fontsize=9,color=color)
    a.set_xlim(0,101)
    a.set_yticks(slots,["Complete support@3\n883 questions","Both exclusive rankings\n123 twins",
                         "Both strict and complete@3\n123 twins"])
    a.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    a.xaxis.grid(True,alpha=.4,zorder=0,color="#c6d1df")
    a.invert_yaxis()
    a.set_facecolor("#fbfcfe")
    clean(a)
    a.tick_params(left=False,bottom=False,axis="both",length=0)
    a.legend(loc="lower left",bbox_to_anchor=(-.05,-.29),ncol=3,frameon=False,columnspacing=.8,fontsize=9,handlelength=1.3)

    labels2=("Neither","Strict only","Complete only","Both")
    cmap=LinearSegmentedColormap.from_list("transitions",("#f4f7fb","#c9dce9","#26658a"))
    b.imshow(np.log1p(counts),cmap=cmap,vmin=0,vmax=np.log1p(counts.max()))
    b.set_xticks(np.arange(4),labels2,rotation=28,ha="right",rotation_mode="anchor",fontsize=9)
    b.set_yticks(np.arange(4),labels2,fontsize=9)
    b.set_xlabel("Learned rank-16 score",fontsize=10)
    b.set_ylabel("Frozen cosine",fontsize=10)
    b.set_title("615 twin × seed trials",loc="left",pad=10,fontsize=12,weight="bold")
    for i,j in np.ndindex(counts.shape):
        b.text(j,i,str(counts[i,j]),ha="center",va="center",fontsize=10,
               color="white" if counts[i,j]>=80 else "#172334",
               weight="bold" if (i,j)==(1,3) else "normal")
    for edge in b.spines.values(): edge.set_visible(False)
    b.tick_params(top=False,left=False,bottom=False,length=0)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.output,dpi=180,facecolor=fig.get_facecolor(),bbox_inches="tight",pad_inches=.22)

if __name__=="__main__":
    main()
