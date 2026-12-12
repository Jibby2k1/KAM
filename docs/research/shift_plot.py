"""Draw curves using only the published anonymous counts and paired gains."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from finite_shift import PANEL, ROOT, analyze, kl, tilt

INK = "#132f43"
GRAY = "#486278"
TEAL = "#00776a"
BLUE = "#305ca9"
RED = "#a14722"
LINE = "#d4e1e9"


def draw():
    table = json.loads(PANEL.read_text())
    result = analyze()
    assert result == json.loads((ROOT / "FINITE_SHIFT_RESULTS.json").read_text())
    n = np.array(table["counts"])
    g = np.array(table["total_gain_nats"]["combined"]).mean(axis=0)
    s = result["results"]["combined"]["pooled"]
    order = (g.sum(0)/n.sum(0)).argsort()
    fig = plt.figure(figsize=(14, 7.45))
    left, right = [fig.add_axes([x,.278,.391,.454]) for x in (.083,.58)]
    fig.text(.046,.91,"What kind of shift could erase the gain?",color=INK,size=23,weight="bold")
    fig.text(.046,.848,"63 San Francisco Fed letters   /   Full reader versus earlier combined reader   /   Mean across three fits",
             color=GRAY,size=13)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=LINE,lw=.9)
        ax.tick_params(colors=GRAY,labelsize=11,length=0,pad=6)
        ax.axhline(0,color=GRAY,lw=1.25)
        ax.set_ylabel("Gain in millinats per token",size=11,color=GRAY,labelpad=9)
    left.set_title("A   Every letter improves overall",loc="left",pad=15,size=15,color=INK,weight="bold")
    x = 1+np.arange(n.shape[1])
    for z, col, marker in [(g[0]/n[0],BLUE,"o"),(g[1]/n[1],RED,"v"),(g.sum(0)/n.sum(0),TEAL,"D")]:
        left.scatter(x,1e3*z[order],color=col,s=23 if col==TEAL else 20,alpha=1 if col==TEAL else .77,
                     marker=marker,edgecolors="none",zorder=4)
    left.set(xticks=[1,15,30,45,63],xlim=(-1,65))
    left.set_xlabel("Letters ordered by overall gain",size=11,color=GRAY,labelpad=8)
    left.legend([Line2D([],[],color=c,marker=m,linestyle="none",markersize=7)
                 for c,m in [(BLUE,"o"),(RED,"v"),(TEAL,"D")]],["Hits","Misses","All tokens"],
                loc="upper center",ncols=3,frameon=False,bbox_to_anchor=(.5,-.198),handletextpad=.3,fontsize=11)
    right.set_title("B   The cheapest shift to a tie",loc="left",pad=15,size=15,color=INK,weight="bold")
    for key, col in [("hit_mix",BLUE),("joint",TEAL)]:
        if key=="hit_mix":
            p = n.sum(1)/n.sum()
            gains = g.sum(1)/n.sum(1)
        else:
            p = n.ravel()/n.sum()
            gains = g.ravel()/n.ravel()
        z = s[key]["tilt"]
        ts = np.linspace(0,z*1.2,190)
        points = [tilt(p,gains,t) for t in ts]
        right.plot([kl(q,p) for q in points],[1000*(q@gains) for q in points],lw=2.65,color=col)
        r = s[key]["kl_nats"]
        right.plot(r,0,marker="o",ms=8,mec="white",color=col,zorder=6)
        dx,dy = (-.039,-7) if key=="joint" else (.006,7)
        right.annotate(f"{r:.3f}",xy=(r,0),xytext=(r+dx,dy),color=col,fontsize=12,weight="bold",
                       arrowprops=dict(arrowstyle="-",color=col))
    right.plot([0,.17],[1e3*s["article"]["floor"]]*2,lw=1.3,color=GRAY,ls="--")
    right.text(.003,6.6,"Floor for whole letters",color=GRAY,fontsize=10.5)
    right.set(xlim=(-.001,.167),ylim=(-12,48),xticks=np.arange(0,.161,.04))
    right.set_xlabel("KL divergence from the observed mix (nats)",size=11,color=GRAY,labelpad=8)
    right.legend([Line2D([],[],color=c,lw=3) for c in [BLUE,TEAL]],["Hit rate only","Hit rate and letter"],
                 loc="upper center",ncols=2,frameon=False,bbox_to_anchor=(.5,-.198),fontsize=11,handlelength=1.6)
    fig.text(.046,.076,"Each point on the left uses its own token count. The dashed line is a lower bound for any mixture of whole letters.",size=11.3,color=GRAY)
    fig.text(.046,.031,"The curves reweight observed outcomes. They describe the same 86,961 tokens and give no guarantee for new text.",size=11.3,color=GRAY)
    fig.savefig(ROOT.parent/"demo"/"finite-shift.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
