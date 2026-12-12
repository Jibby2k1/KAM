"""Check aggregate accounting and plot the projection comparison."""
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

BASE=Path(__file__).resolve().parent
FOLDER=BASE.parent/"demo"
ROWS=[("diagnostic","Web"),("apnic","APNIC"),("datacite","DataCite")]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def close(u,v):return np.testing.assert_allclose(u,v,rtol=0,atol=1e-10)

def plot(d):
    ink="#122f43";gray="#4f687b";green="#00776b";red="#a5451f";blue="#315ca9"
    fig=plt.figure(figsize=(14,7.7))
    fig.text(.053,.909,"Does matching the reader matter for prediction?",size=22,weight="bold",color=ink)
    fig.text(.053,.85,"Closest fixed-decoder mixture   /   Three frozen fits   /   The forecast and the observed next token give different tests",size=12.6,color=gray)
    a,b=[fig.add_axes(box) for box in ((.123,.302,.354,.429),(.57,.302,.38,.429))]
    for ax in (a,b):
        ax.grid(axis="x",color="#d1e0e9");ax.set_axisbelow(True);ax.axvline(0,color=gray,lw=1.15)
        ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=gray,labelsize=11,pad=8)
        ax.set(ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=[s for _,s in ROWS] if ax is a else [""]*3)
    a.set_title("A    How costly is the change?",size=14,color=ink,weight="bold",loc="left",pad=16)
    b.set_title("B    Which tokens pay the cost?",size=14,color=ink,weight="bold",loc="left",pad=16)
    for i,(k,name) in enumerate(ROWS):
        q=d["scores"][k];c=q["comparisons"]["geometry_over_projected"]
        for j,(t,label,col,m) in enumerate([(q["distances"]["forward_kl"],"Reader as truth",blue,"o"),(c["token"],"Actual words",green,"D")]):
            y=2-i+.13-.26*j
            a.plot([1000*w for w in t["interval"]],[y]*2,color=col,lw=2.4)
            a.plot(t["mean"]*1000,y,marker=m,color=col,ms=10,mec="white",label=label if i==0 else None)
        for metric,label,col in [("token_hit","Hits",red),("token_miss","Misses",blue)]:
            v=c[metric]["mean"]*1000
            b.barh(2-i,v,height=.32,color=col,label=label if i==0 else None)
            b.text(v,2-i+.25,f"{v:+.2f}",color=col,weight="bold",ha="center",size=11)
        b.plot(c["token"]["mean"]*1000,2-i,marker="D",color=green,mec="white",ms=10,label="Net" if i==0 else None)
    for ax in (a,b):
        ax.margins(x=.12)
        ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.217),ncols=3,fontsize=11)
        ax.set_xlabel("Millinats per total target",size=11,color=gray,labelpad=8)
    fig.text(.053,.086,"Positive values favor the free reader. The left bars show paired 95% intervals from host or date resampling. All sources were examined earlier.",size=11,color=gray)
    fig.text(.053,.04,"The mixture uses the free reader to construct its own prediction. It measures imitation of that reader. No competing gate was trained.",size=11,color=gray)
    fig.savefig(FOLDER/"imitation.png",dpi=140)
    plt.close(fig)

def check():
    d=load(BASE/"MIXTURE_PROJECTION_RESULTS.json")
    assert d["parent"]==sha(BASE/"MEMBERSHIP_RESULTS.json")
    prior=load(BASE/"MEMBERSHIP_RESULTS.json")
    for (role,_),n in zip(ROWS,[53999,68510,36896]):
        row=d["scores"][role]
        assert row["counts"]["all"]==row["counts"]["eligible"]==[n]*3
        assert max(row["checks"].values())<1e-9
        for arm,stat in row["levels"].items():
            close(stat["ppl"],np.exp(stat["token"]["mean"]))
            if arm in ("combined","geometry"):
                close(stat["ppl"],prior["scores"][role]["levels"][arm]["ppl"])
        for name,stats in row["comparisons"].items():
            new,old=name.split("_over_")
            g=stats["token"]
            close(g["mean"],row["levels"][old]["token"]["mean"]-row["levels"][new]["token"]["mean"])
            for col in ("mean","by_seed"):
                close(g[col],np.add(stats["token_hit"][col],stats["token_miss"][col]))
                close(g[col],np.add(stats["event"][col],stats["conditional"][col]))
            assert stats["material"]==(g["interval"][0]>0 and min(g["by_seed"])>=.001)
        c=row["comparisons"]
        close(row["retained_gain"]["mean"],c["projected_over_combined"]["token"]["mean"]/c["geometry_over_combined"]["token"]["mean"])
    for k,b in d["material"].items():
        assert b==all(d["scores"][a]["comparisons"][k]["material"] for a in ("apnic","datacite"))
    return d


if __name__=="__main__":
    plot(check())
