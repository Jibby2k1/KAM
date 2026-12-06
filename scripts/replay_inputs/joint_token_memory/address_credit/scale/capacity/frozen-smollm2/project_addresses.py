"""Plot measured query/key geometry and audit rank fidelity in the plotted plane."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import normalize

from address_head import AddressHead, FAR_SLOTS, NEAR_SLOTS
from fit_address import SEEDS, FitInputs, load, read, sha, write

ARMS = ("dot-correct", "product-correct")
COLORS = dict(query="#294c73", gold="#108172", wrong="#a25235")


def grouped_sample(groups):
    seen, rows = set(), []
    for index in np.random.default_rng(781163).permutation(len(groups)):
        if groups[index] not in seen:
            seen.add(groups[index])
            rows.append(index)
    assert len(rows) >= 160
    return tuple(np.asarray(rows[i:i+n]) for i,n in ((0,64),(64,32),(96,64)))


def fitted_plane(raw, index):
    q = normalize(raw["query"][index].double(), dim=-1).flatten(0, 1)
    k = normalize(raw["key"][index, ::16].double(), dim=-1).flatten(0, 1)
    # Fixed origin makes the displayed coordinates compatible with the score audit.
    # This is the leading singular subspace of normalized inputs, without centering.
    _, singular, vt = torch.linalg.svd(torch.cat((q,k)), full_matrices=False)
    basis = vt.T
    spectrum = singular.square() / singular.square().sum()
    return basis, spectrum


def margin(scores, eligible_mask, masks):
    margins = []
    for mask, size in zip(masks,(NEAR_SLOTS,FAR_SLOTS),strict=True):
        correct, gold_ix = scores.masked_fill(~(eligible_mask & mask),-torch.inf).max(-1)
        other, wrong_ix = scores.masked_fill(~(~eligible_mask & mask),-torch.inf).topk(size,dim=-1)
        margins.append((correct - other[..., -1], gold_ix, wrong_ix[..., -1]))
    front = margins[0][0] >= margins[1][0]
    return tuple(torch.where(front,a,b) for a,b in zip(*margins,strict=True))


@torch.inference_mode()
def measure(net, raw, masks, plane, sampled):
    observations = []
    examples = []
    for start in range(0,len(sampled),8):
        ix = sampled[start:start+8]
        q = normalize(net.query(raw["query"][ix].double()),dim=-1)
        k = normalize(net.key(raw["key"][ix].double()),dim=-1)
        tok = raw["tokens"][ix]
        truth = tok[:, -q.shape[1]:]
        gold = tok[:, None, 1:-1] == truth[..., None]
        eligible = (gold & (masks[0] | masks[1])).any(-1) & ~raw["lex_hit"][ix]
        full = q @ k.transpose(-1,-2)
        # This diagnostic measures the ordinary dot component of both trained heads.
        orig, gold_ix, wrong_ix = margin(full,gold,masks)
        pcs = []
        for dims in (2,8):
            u,v = q @ plane[:,:dims], k @ plane[:,:dims]
            pc, _, _ = margin(u @ v.transpose(-1,-2),gold,masks)
            pcs.append(pc)
        valid = eligible & orig.isfinite() & pcs[0].isfinite() & pcs[1].isfinite()
        observations.append(torch.stack((orig[valid],pcs[0][valid],pcs[1][valid])).T.numpy())
        u,v = q @ plane[:,:2], k @ plane[:,:2]
        for local in range(len(ix)):
            valid_index = torch.nonzero(valid[local],as_tuple=False).squeeze(-1)
            if len(valid_index):
                pick = valid_index[int(ix[local]) % len(valid_index)]
                examples.append(torch.stack((u[local,pick],v[local,gold_ix[local,pick]],
                                             v[local,wrong_ix[local,pick]])).numpy())
    return np.concatenate(observations), np.asarray(examples)


def metrics(values):
    off = values[:,0]
    return {str(k): dict(correlation=float(np.corrcoef(off, values[:,j])[0,1]),
                         same_side=float(np.mean((off>0)==(values[:,j]>0))))
            for j,k in enumerate((2,8),1)}


def render(final, output, example_seed):
    fig, axes = plt.subplots(2,2,figsize=(10.6,8.1),facecolor="#f7f8f4")
    fig.subplots_adjust(left=.13,right=.96,top=.83,bottom=.15,wspace=.27,hspace=.4)
    fig.text(.08,.945,"What a two-dimensional view preserves", color="#22364b",
             fontsize=20,weight="bold")
    fig.text(.08,.895,"Frozen SmolLM2 · shared validation plane · dot component of both heads",
             color="#4b6172",fontsize=11)
    for i,(arm,title) in enumerate(zip(ARMS,("Cosine head","Squared-coordinate head"),strict=True)):
        values, examples = final[arm][example_seed]
        ax = axes[0,i]
        ax.set_title(title,loc="left",weight="bold",fontsize=13)
        for j,(name,label,marker) in enumerate((("query","Query","o"),("gold","Correct key","^"),
                                               ("wrong","Boundary distractor","s"))):
            ax.scatter(*examples[:,j].T,label=label,marker=marker,s=26,
                       color=COLORS[name],alpha=.62)
        ax.set(xlim=(-1,1),ylim=(-1,1),xlabel="First axis",ylabel="Second axis",aspect="equal")
        ax = axes[1,i]
        density=ax.hexbin(values[:,0],values[:,1],gridsize=33,mincnt=1,cmap="GnBu",bins="log")
        limits = max(float(np.abs(values[:,:2]).max()),.2)
        ax.set(xlim=(-limits,limits),ylim=(-limits,limits),xlabel="48-dimensional dot margin",
               ylabel="2-dimensional projected margin",aspect="equal")
        ax.text(.04,.94,f"Same side: {metrics(values)['2']['same_side']:.1%}",transform=ax.transAxes,
                va="top",fontsize=9,color="#22364b")
        ax.plot([-limits,limits],[-limits,limits],color="#8b9994",linestyle="--",linewidth=1)
    for ax in axes.flat:
        ax.axhline(0,color="#a8b2b0",linewidth=.8)
        ax.axvline(0,color="#a8b2b0",linewidth=.8)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_facecolor("#f7f8f4")
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncols=3,frameon=False,bbox_to_anchor=(.51,.043))
    fig.savefig(output,dpi=163)
    plt.close(fig)


@torch.inference_mode()
def run(root,output):
    seal = read(root/"FIT_SEAL.json")
    with np.load(root/"features/validation.npz",allow_pickle=False) as data:
        groups=data["groups"]
    nominate, independent, score = grouped_sample(groups)
    assert len(set(groups[np.concatenate((nominate,independent,score))])) == 160
    result, final = {}, {}
    for seed in SEEDS:
        raw, _, reference = load(root/"features","validation",seed,"cpu")
        fit=FitInputs(raw)
        primary, spectrum = fitted_plane(raw,nominate)
        alternate, _ = fitted_plane(raw,independent)
        for arm in ARMS:
            name=f"{arm}-{seed}"
            pick=seal["selections"][name]
            state=root/"fits"/name/f"step-{pick['step']}.pt"
            assert sha(state)==pick["checkpoint"] and reference["sha256"]==seal["inputs"]["validation"]
            net=AddressHead(raw["query"].shape[-1],arm.startswith("product")).double().eval()
            net.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
            values, examples=measure(net,raw,(fit.near,fit.far),primary,score)
            alt,_=measure(net,raw,(fit.near,fit.far),alternate,score)
            np.testing.assert_allclose(values[:,0],alt[:,0],rtol=0,atol=1e-14)
            result[name]=dict(eligible=len(values), primary=metrics(values), alternate=metrics(alt),
                              step=pick["step"])
            final.setdefault(arm,{})[seed]=(values,examples)
    render(final,output/"frozen-address-projection.png",SEEDS[0])
    write(output/"address-projection.json",dict(
        method="leading right singular vectors of normalized initialization features",
        base_hosts=len(nominate), alternate_hosts=len(independent), evaluated_hosts=len(score),
        axes_energy={str(k):float(spectrum[:k].sum()) for k in (2,8)},
        seal=sha(root/"FIT_SEAL.json"), code=sha(Path(__file__)), comparisons=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    run(args.root,args.output)
