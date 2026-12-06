"""Show occurrence-level credit and the resulting gradient direction changes."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROUTES = (
    ("score", "Candidate scores", "#315f7e"),
    ("shared_embedding", "Shared embeddings", "#a44c22"),
    ("query_projection", "Query projection", "#2b7b64"),
    ("key_projection", "Key projection", "#6e5395"),
)
ARMS = (("dot","NLL-only dot"), ("positive","Correct labels"), ("sham","Age-shifted labels"))


def draw(data, target):
    fig, ax=plt.subplots(2,3,figsize=(10.7,5.8),layout="constrained",sharex=True,sharey="row")
    for col,(arm,label) in enumerate(ARMS):
        snapshots=data["results"][arm]
        ages=sorted(snapshots,key=int)
        tokens=np.array([int(n)*1024/1e6 for n in ages])
        ax[0,col].set_title(label,fontweight="bold")
        for key,label,color in (("assignment_peak","Largest share","#a44c22"),
                                ("assignment_effective_share","Effective share relative to uniform","#315f7e")):
            t=[snapshots[n][key] for n in ages]
            mean=np.asarray([v["mean"] for v in t])
            lo,hi=np.asarray([v["source_seed_ci"] for v in t]).T
            ax[0,col].plot(tokens,mean,color=color,marker="o",label=label)
            ax[0,col].vlines(tokens,lo,hi,color=color,alpha=.62)
        for key,label,color in ROUTES:
            path=[]
            for n in ages:
                row=snapshots[n]
                v=row["score_direction"] if key=="score" else [p[key] for p in row["parameters"]]
                path.append([p["cosine"] for p in v])
            mu=np.array(path)
            ax[1,col].plot(tokens,mu.mean(1),color=color,marker="o",label=label)
            ax[1,col].vlines(tokens,mu.min(1),mu.max(1),color=color,alpha=.62)
        ax[1,col].axhline(.95,color="#858b96",linestyle=":",linewidth=1)
        ax[1,col].set_xlabel("Training targets (millions)")
        ax[1,col].set_xticks(tokens,["0","2.10","8.39"])
        for row in ax[:,col]:
            row.grid(axis="y",alpha=.12)
            row.spines[["top","right"]].set_visible(False)
    ax[0,0].set_ylabel("Share on multi-occurrence targets")
    ax[1,0].set_ylabel("Cosine with original gradient")
    ax[0,0].legend(fontsize=7.2,frameon=False,loc="best")
    h,l=ax[1,0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncols=len(ROUTES),frameon=False,fontsize=9)
    fig.suptitle("Training credit within repeated-token candidates",fontweight="bold",fontsize=14)
    fig.savefig(target,dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
