"""Plot the miss tradeoff, event decomposition and held membership calibration."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOURCES=dict(crec="Senate",book="Gutenberg")
COLORS=dict(crec="#226e77",book="#b04d32")


def read(p):
    return json.loads(p.read_text())


def draw(results,membership,out):
    fig,axes=plt.subplots(1,3,figsize=(14.1,4.05),layout="constrained")
    keys=(("free:affine_rank_over_base","Unrestricted"),
          ("preserve:affine_rank_over_base","Preserve misses"),
          ("preserve:affine_rank_over_scalar","Preserve vs tuned scalar"))
    for i,(k,label) in enumerate(keys):
        for j,(source,name) in enumerate(SOURCES.items()):
            a=results[source]["paired"][k]["all"]
            m=a["mean"]
            lo,hi=a["document_ci"]
            axes[0].errorbar(m,i+.14*(2*j-1),xerr=[[m-lo],[hi-m]],fmt="o",capsize=3,
                             color=COLORS[source],label=name if i==0 else None)
    axes[0].set_yticks(range(len(keys)),[z[1] for z in keys])
    axes[0].invert_yaxis()
    axes[0].axvline(0,color="#687785",lw=.8)
    axes[0].legend(frameon=False,fontsize=9)
    axes[0].set(title="Cache gains with a stronger base",xlabel="NLL saved (nats/byte)")
    for j,(source,name) in enumerate(SOURCES.items()):
        for k,regime in enumerate(("free","preserve")):
            values=membership[source][regime]["strata"]["all"]["entries"]
            xx=j*3+k
            m,c=values["membership"]["mean"],values["conditional"]["mean"]
            axes[1].bar(xx,m,width=.65,color="#417b85",label="Membership" if xx==0 else None)
            axes[1].bar(xx,c,width=.65,bottom=m if (m*c)>0 else 0,color="#9d653d",
                        label="Within candidates" if xx==0 else None)
    axes[1].axhline(0,color="#687785",lw=.8)
    axes[1].set_xticks([0,1,3,4],["Senate\nFree","Senate\nPreserve","Books\nFree","Books\nPreserve"])
    axes[1].set(title="Where the gain comes from",ylabel="NLL saved (nats/byte)")
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].plot([0,1],[0,1],":",color="#687785",label="Perfect calibration")
    for source,name in SOURCES.items():
        for key,style in (("before","--"),("after","-")):
            x=np.asarray(membership[source]["free"]["bins"][key])
            x=x[x[:,0]>=100]
            axes[2].plot(x[:,1]/x[:,0],x[:,2]/x[:,0],style,marker="o",ms=3,
                         color=COLORS[source],label=f"{name} {'base' if key=='before' else 'unrestricted'}")
    axes[2].set(xlim=(0,1),ylim=(0,1),title="Is the answer somewhere in the cache?",
                xlabel="Predicted membership probability",ylabel="Observed membership frequency")
    axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(out,dpi=190)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("result","membership","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    draw(read(a.result)["results"],read(a.membership)["results"],a.out)
