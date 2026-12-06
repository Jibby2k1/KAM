"""Plot paired capability changes and the archived recovery/likelihood tradeoff."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PRIMARY=(("lambada","exact_greedy","LAMBADA"),
         ("hellaswag","sum_choice","HellaSwag"),
         ("arc_easy","sum_choice","ARC-Easy"))
MODEL=(("factorized","Factorized","#177c70"),("mixture","Mixture","#a45131"),
       ("adapter_only","Adapter only","#536c8f"))
BG="#f7f8f4"
INK="#243a4b"


def selector_summary(receipts, previous):
    matched={r["seed"]:r for r in previous}
    assert [r["seed"] for r in receipts]==[220517,220531,220549]
    assert len({(r["checkpoint"],r["protocol"],tuple(r["validation"]),r["code"]) for r in receipts})==1
    rows=[]
    for r in receipts:
        seed=r["seed"]
        m=matched[seed]
        assert r["order"]==m["order"] and r["validation"]==m["validation"] and r["dose"]==m["dose"]
        assert [t["exposure"] for t in r["trajectory"]]==[0,131072,262144]
        assert r["trainable"]=={f"{p}-{a}":196624 if p=="learned" else 16
                                for p in ("fixed","learned") for a in ("factorized","mixture")}
        assert all(t["dev"]["targets"]==16384 for t in r["trajectory"])
        final=r["trajectory"][-1]["dev"]
        assert final["eligible"]==7233
        rows.append(dict(seed=seed,eligible=final["eligible"],targets=final["targets"],
                         lexical=final["lexical_nll"],native=final["native_nll"],arms=final["arms"]))
    return dict(source="archival-validation",fits=rows)


def plot(classic,selector,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.85),facecolor=BG)
    fig.subplots_adjust(left=.12,right=.96,bottom=.26,top=.71,wspace=.38)
    fig.text(.06,.923,"Capability retention and selector learning",fontsize=19,weight="bold",color=INK)
    fig.text(.06,.839,"SmolLM2-1.7B · fixed classic panels and a separate archived selector test",fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3",lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    for i,(arm,label,color) in enumerate(MODEL):
        for j,(task,metric,_) in enumerate(PRIMARY):
            row=classic["tasks"][task]["metrics"][metric]["contrasts"][f"{arm}_vs_native"]
            y=2-j+(i-1)*.16
            a.hlines(y,*row["interval_pp"],color=color,lw=1.5)
            a.scatter(row["gain_pp"],y,color=color,s=22)
    a.set_yticks([2,1,0],labels=[x[2] for x in PRIMARY])
    a.axvline(0,color="#839a98",lw=.8)
    a.set_title("Change from untouched accuracy",loc="left",weight="bold",color=INK,fontsize=11)
    a.set_xlabel("Paired change (percentage points)",fontsize=9,color=INK)
    a.set_ylim(-.4,2.4)
    a.legend(handles=[Line2D([],[],color=c,marker="o",label=l) for _,l,c in MODEL],
             ncols=2,loc="upper center",bbox_to_anchor=(.52,-.19),frameon=False,fontsize=8)
    for mode,title,color in MODEL[:2]:
        points=[]
        for row in selector["fits"]:
            f=row["arms"][f"fixed-{mode}"]
            u=row["arms"][f"learned-{mode}"]
            points.append((100*(u["recovered"]-f["recovered"])/row["eligible"],
                           1000*(f["nll"]-u["nll"])))
        xy=np.asarray(points)
        b.scatter(*xy.T,label=title,color=color,s=28)
        b.scatter(*xy.mean(0),color=color,s=85,marker="D",edgecolor=INK)
    b.axvline(0,color="#839a98",lw=.8)
    b.axhline(0,color="#839a98",lw=.8)
    b.set_title("Learning the selector with native states fixed",loc="left",weight="bold",color=INK,fontsize=11)
    b.set_xlabel("Eligible recovery gain (percentage points)",fontsize=9,color=INK)
    b.set_ylabel("NLL gain (millinats/token)",fontsize=9,color=INK)
    b.legend(loc="upper center",bbox_to_anchor=(.52,-.19),frameon=False,ncols=2,fontsize=8)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("classic","selector","previous","selector_summary","figure"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    parsed=lambda f:json.loads(f.read_text())
    s=selector_summary(parsed(a.selector),parsed(a.previous))
    a.selector_summary.write_text(json.dumps(s,sort_keys=True,indent=2)+"\n")
    plot(parsed(a.classic),s,a.figure)
