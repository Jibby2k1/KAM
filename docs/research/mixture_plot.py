"""Verify probability accounting and draw the two frozen interventions."""
from pathlib import Path
from hashlib import sha256
from math import exp
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
ink="#153348"
gray="#50677b"
blue="#315ca5"
green="#00796c"
orange="#a7441f"
line="#d2e0e7"
groups=[("diagnostic","Web diagnostic",53999),("apnic","APNIC",68510),("datacite","DataCite",36896)]


def validate():
    study=json.loads((root/"MIXTURE_BOUNDARY_RESULTS.json").read_text())
    assert study["parent"]==sha256((root/"MEMBERSHIP_RESULTS.json").read_bytes()).hexdigest()
    assert study["threshold"]==1e-6
    for key,label,num in groups:
        score=study["scores"][key]
        assert score["targets"]==num and max(score["checks"].values())<1e-9
        sites=score["sites"]
        assert sites["all"]["counts"]==[num]*3
        assert sites["eligible"]["counts"]==[num]*3
        for a in score["levels"].values():
            assert abs(exp(a["token"]["mean"])-a["ppl"])<1e-10
        for k in ("native_floor","stock_floor"):
            g="geometry_over_"+k
            terms=sites["all"]["comparisons"][g]
            gain=terms["token"]
            assert abs(gain["mean"]-terms["hit"]["mean"]-terms["miss"]["mean"])<1e-10
            assert abs(gain["mean"]-terms["event"]["mean"])<1e-10
            assert terms["hit"]["mean"]<=1e-10 and terms["miss"]["mean"]>=-1e-10
            assert abs(gain["mean"]-(score["levels"][k]["token"]["mean"]-
                                      score["levels"]["geometry"]["token"]["mean"]))<1e-10
            assert abs(gain["mean"]-sites[k]["share"]["mean"]*
                       sites[k]["comparisons"][g]["token"]["mean"])<1e-10
            assert score["material"][k]==(min(gain["by_seed"])>=.001 and gain["interval"][0]>0)
        n=sites["native_floor"]["share"]["mean"]
        shape=score["structural"]["meets_native"]
        assert abs(n+sites["meets_native"]["share"]["mean"]-1)<1e-10
        assert abs(shape["remembered_fail"]["rate"]["mean"]-
                   sum(shape["remembered_fail"]["counts"])/sum(sites["meets_native"]["counts"]))<1e-10
    for k,v in study["material"].items():
        assert v==all(study["scores"][s]["material"][k] for s in ["apnic","datacite"])
    return study["scores"]


def plot():
    records=validate()
    fig=plt.figure(figsize=(14,7.5))
    left,right=[fig.add_axes(box) for box in [[.151,.32,.318,.40],[.558,.32,.393,.40]]]
    fig.text(.046,.906,"Which predictions can a copy gate make?",size=22,weight="bold",color=ink)
    fig.text(.046,.843,"A mixture with memory can only raise the decoder’s total probability on remembered words or leave it unchanged.",size=12.2,color=gray)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8,labelsize=11,colors=gray)
        ax.grid(axis="x",color=line)
        ax.set_axisbelow(True)
        ax.set_ylim(-.46,2.46)
        ax.set_yticks([2,1,0],labels=[s for _,s,_ in groups] if ax is left else [""]*3)
    left.set_xlim(0,1)
    left.set_xticks([0,.25,.50,.75,1])
    left.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    left.set_title("Where the mixture falls short",size=14,color=ink,loc="left",weight="bold",pad=18)
    right.set_title("Value of lifting each restriction",size=14,color=ink,loc="left",weight="bold",pad=18)
    right.axvline(0,color=gray,lw=1.4)
    for i,(key,label,num) in enumerate(groups):
        row=records[key]
        first=row["sites"]["native_floor"]["share"]["mean"]
        second=(1-first)*row["structural"]["meets_native"]["remembered_fail"]["rate"]["mean"]
        start=0
        for w,c in [(first,orange),(second,blue),(1-first-second,line)]:
            left.barh(2-i,w,height=.47,left=start,color=c)
            if w>.14:
                left.text(start+w/2,2-i,f"{100*w:.1f}%",ha="center",va="center",color=ink if c==line else "white",weight="bold",size=11)
            start+=w
        for k,hue,marker,d in [("native_floor",orange,"D",.14),("stock_floor",green,"o",-.14)]:
            rec=row["sites"]["all"]["comparisons"]["geometry_over_"+k]["token"]
            y=2-i+d
            right.plot([1000*v for v in rec["interval"]],[y]*2,color=hue,lw=2.5)
            right.plot(1000*rec["mean"],y,marker,color=hue,ms=10,mec="white",mew=1.3)
    right.margins(x=.09)
    left.set_xlabel("Share of evaluated tokens",color=gray,labelpad=9,size=11)
    right.set_xlabel("Gain in millinats per token   ·   positive favors the free reader",color=gray,labelpad=9,size=10.5)
    left.legend([Line2D([],[],color=c,lw=7) for c in [orange,blue,line]],
                ["Total too low","Word too low","Other"],loc="upper center",frameon=False,
                ncols=3,bbox_to_anchor=(.5,-.23),columnspacing=1.2,handlelength=1.1,fontsize=10)
    right.legend([Line2D([],[],color=c,marker=m,ms=8) for c,m in [(orange,"D"),(green,"o")]],
                 ["Decoder minimum","Copier minimum"],loc="upper center",frameon=False,
                 ncols=2,bbox_to_anchor=(.5,-.23),columnspacing=1.5,handlelength=1.4,fontsize=10.5)
    fig.text(.046,.088,"Blue counts cases that pass the total constraint but have a remembered-word deficit above 0.000001 in summed probability.",color=gray,size=10.7)
    fig.text(.046,.043,"The right panel changes only total memory probability. Paired 95% intervals resample hosts or dates with all three fitted seeds together.",color=gray,size=10.7)
    fig.savefig(root.parent/"demo"/"mixture-boundary.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    plot()
