"""Compare PCA variance, causal score importance and retrieval sufficiency."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS=("dot","positive","sham")
SEEDS=(220517,220531,220549)
RANKS=(1,2,4,8)
BANDS=(("near",16),("far",8))
STYLE={"dot":("NLL-only dot","#62788e"),"positive":("Correct address labels","#167b74"),"sham":("Shifted labels","#a76044")}


def read(path):
    return json.loads(path.read_text())


def aggregate(folder):
    r={a:[read(folder/f"{s}-{a}.json") for s in SEEDS] for a in ARMS}
    assert len({(x["seal"],x["protocol"],x["age"]) for block in r.values() for x in block})==1
    ids=sorted(r["dot"][0]["rows"]["full"]["near"])
    assert len(ids)==32
    modes=sorted(r["dot"][0]["rows"])
    assert len(modes)==17
    output={}
    for arm,refs in r.items():
        assert [(x["arm"],x["seed"]) for x in refs]==[(arm,s) for s in SEEDS]
        eig=np.asarray([x["eig_fraction"] for x in refs])
        assert eig.shape==(3,48)
        assert np.allclose(eig[:,-1],1.)
        arms_out={"cumulative_key_variance":{d:float(eig[:,d-1].mean()) for d in RANKS}}
        for band,budget in BANDS:
            base=np.array([[x["rows"]["full"][band][g] for g in ids] for x in refs])
            assert np.all(base[:,:,0]==128)
            assert np.array_equal(base[:,:,1],base[:,:,0]*budget)
            output_rows={}
            for name in modes:
                assert all(set(x["rows"][name][band])==set(ids) for x in refs)
                rows=np.array([[x["rows"][name][band][g] for g in ids] for x in refs])
                assert np.array_equal(rows[...,[0,4,6]],base[...,[0,4,6]])
                n,overlap,exact,cert,opportunity,hit,tie,error=rows.sum((0,1))
                assert 0<=cert<=exact<=n and 0<=hit<=opportunity
                output_rows[name]=dict(overlap=float(overlap/(n*budget)), exact=float(exact/n),
                    certified=float(cert/n), eligible=int(opportunity/len(SEEDS)), recovery=float(hit/opportunity),
                    boundary_tie=float(tie/n), mean_max_score_error=float(error/n))
            # Paired uncertainty for motivated rank two and eight comparisons.
            changes={}
            rng=np.random.default_rng(781650)
            h=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=16000)
            s=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(h))
            for dim in (2,8):
                block={}
                for mode in ("keep","remove"):
                    p=np.asarray([[x["rows"][f"pca/{mode}/{dim}"][band][g] for g in ids] for x in refs])
                    for bank_name,control in (("full",base),("random",np.asarray(
                            [[x["rows"][f"random/{mode}/{dim}"][band][g] for g in ids] for x in refs]))):
                        c=(p[:,:,5]-control[:,:,5])
                        d=base[:,:,4]
                        sample=h@c.T
                        normal=h@d.T
                        block[f"{mode}/{bank_name}"]=dict(mean=float(c.sum()/d.sum()),
                            source_seed_ci=np.quantile((sample*s).sum(1)/(normal*s).sum(1),[.025,.975]).tolist())
                changes[dim]=block
            arms_out[band]=dict(conditions=output_rows,contrasts=changes)
        output[arm]=arms_out
    return dict(hosts=len(ids),models=output)


def draw(data,out):
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.3),layout="constrained")
    nums=np.arange(len(RANKS))
    for arm,(name,color) in STYLE.items():
        table=data["models"][arm]
        axes[0,0].plot(nums,[100*table["cumulative_key_variance"][r] for r in RANKS],
                       color=color,marker="o",linewidth=2,label=name)
        for i,(band,_) in enumerate(BANDS):
            ax=axes[1,i]
            ax.plot(nums,[100*table[band]["conditions"][f"pca/keep/{r}"]["recovery"] for r in RANKS],
                    color=color,marker="o",linewidth=2)
            ax.axhline(100*table[band]["conditions"]["full"]["recovery"],color=color,linestyle=":",linewidth=1)
        ax=axes[0,1]
        for kind,linestyle in (("pca","-"),("random","--")):
            ax.plot(nums,[100*table["far"]["conditions"][f"{kind}/keep/{r}"]["overlap"] for r in RANKS],
                    color=color,linestyle=linestyle,marker="o",linewidth=1.8)
    axes[0,0].set(title="Variance retained by key PCA",ylabel="Development variance (%)",ylim=(0,104))
    axes[0,0].legend(frameon=False,fontsize=9)
    axes[0,1].set(title="Distant shortlist overlap with the full model",ylabel="Shared slots (%)",ylim=(0,104))
    axes[0,1].plot([],[],color="#41576a",label="Key PCA")
    axes[0,1].plot([],[],color="#41576a",linestyle="--",label="Random subspace")
    axes[0,1].legend(loc="upper left",frameon=False,fontsize=9)
    axes[1,0].set(title="Nearby recovery on eligible misses",ylabel="Recovery (%)")
    axes[1,1].set(title="Distant recovery on eligible misses",ylabel="Recovery (%)")
    for ax in axes.flat:
        ax.set(xticks=nums,xticklabels=RANKS,xlabel="Kept directions")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("Do the dominant key directions preserve retrieval?",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=aggregate(a.receipts)
    a.summary.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    draw(result,a.figure)
