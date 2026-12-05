"""Plot the checked cohort geometry and source-screening denominators."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK="#142539"
TEAL="#157a85"
ORANGE="#ad533b"
GRAY="#68768a"


def plot(report,out):
    fig,(components,roster)=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[1.2,1]})
    fig.subplots_adjust(left=.225,right=.96,top=.72,bottom=.20,wspace=.52)
    order=("reserved_components","training_overlap_components","no_rendered_member_components","admitted_components_before_cap")
    shades=(GRAY,GRAY,GRAY,TEAL)
    count=[report["component_filter"].get(key,0) for key in order]
    pos=np.arange(len(count))
    components.barh(pos,count,color=shades,height=.63)
    components.set_yticks(pos,["Known history","Archived fit overlap","No valid rendering","Available before cap"])
    components.invert_yaxis()
    components.set_xlim(0,max(800,max(count)*1.14))
    components.set_xlabel("Connected components")
    components.set_title("Why source groups were removed",loc="left",fontweight="bold")
    for i,v in enumerate(count):
        components.text(v+10,i,f"{v:,}",va="center",color=INK,fontsize=9)
    x=np.arange(2)
    records=report["eligibility"]
    categories=("parent_by_native_link","redaction_eligible_by_native_link")
    old=[records[key]["unlinked"] for key in categories]
    linked=[records[key]["linked"] for key in categories]
    roster.bar(x,old,color=TEAL,width=.52,label="Unlinked")
    roster.bar(x,linked,bottom=old,color=ORANGE,width=.52,label="Linked")
    for i,(u,l) in enumerate(zip(old,linked,strict=True)):
        roster.text(i,u/2,str(u),ha="center",va="center",color="white",fontweight="bold")
        roster.annotate(f"{l} linked",xy=(i,u+l),xytext=(i+.44,u+l+8),ha="center",fontsize=9,
                        arrowprops={"arrowstyle":"-","color":ORANGE},color=ORANGE)
    roster.set_xticks(x,["Fixed parent\nroster","Eligible for\nredaction"])
    roster.set_xlim(-.5,1.78)
    roster.set_ylim(0,210)
    roster.set_ylabel("Question families")
    roster.set_title("Families with a valid edit",loc="left",fontweight="bold")
    for ax,axis in ((components,"x"),(roster,"y")):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis=axis,alpha=.2)
        ax.set_axisbelow(True)
    fig.text(.065,.95,"Native HotpotQA bridge-cue preflight",va="top",color=INK,fontsize=18,fontweight="bold")
    fig.text(.065,.85,"Exact source and known historical context overlap are screened before redaction.",
             va="top",color=GRAY,fontsize=10)
    fig.text(.065,.061,"The screen measures source eligibility. Full historical exposure verification remained open.",
             color=GRAY,fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("preflight",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    plot(json.loads(args.preflight.read_bytes()),args.out)
