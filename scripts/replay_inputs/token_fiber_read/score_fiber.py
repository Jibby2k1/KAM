"""Evaluate frozen read heads, matched contrasts, and their output-map edits."""
import argparse
from pathlib import Path

import numpy as np

from fiber_model import equal_groups, load, read, record_probs_np, sha, write
from fit_fiber import BACKBONES, scoring_lock

PRIMARY="group/ordinary"
CONTROL="record/ordinary"


def contrast(values_a, values_b, docs, masks=None):
    sums=[]
    for k in docs:
        change=np.log(values_a[k]/values_b[k])
        if masks is not None:
            change=change[masks[k]]
        sums.append((len(change),change.sum()))
    rows=np.asarray(sums)
    random=np.random.default_rng(105581).integers(len(rows),size=(10000,len(rows)))
    picks=rows[random].sum(1)
    use=picks[:,0]>0
    if not use.any():
        return dict(gain=None,ci95=None,targets=0,documents=len(docs))
    ci=np.quantile(picks[use,1]/picks[use,0],[.025,.975]).tolist()
    return dict(gain=float(rows[:,1].sum()/rows[:,0].sum()),ci95=ci,
                targets=int(rows[:,0].sum()),documents=len(docs))


def prob(data, weights):
    return data["common"]+data["coeff"]*(weights*data["hit"]).sum(1)


def intervention(data):
    """Swap the output names of whole groups at fixed record weights."""
    labels=data["labels"]
    anchor=data["w"]
    groups=equal_groups(labels,anchor>0)
    gold=data["hit"]
    count=groups.sum(2)
    mass=np.einsum("bij,bj->bi",groups,anchor)
    first=(anchor>0)&~np.tril(groups,k=-1).any(2)
    swap=labels.copy()
    decoy=labels.copy()
    matched=np.zeros(len(gold),bool)
    eligible=gold.any(1)&((first&~gold).sum(1)>=2)
    for n in np.flatnonzero(eligible):
        y=np.flatnonzero(first[n]&gold[n])[0]
        rivals=np.flatnonzero(first[n]&~gold[n])
        d=np.abs(mass[n,rivals]-mass[n,y])
        close=rivals[np.argmin(d)]
        ii,jj=np.triu_indices(len(rivals),k=1)
        a=rivals[ii]
        b=rivals[jj]
        dose=abs(mass[n,y]-mass[n,close])
        multiplicity=np.sort([count[n,y],count[n,close]])
        candidates=np.sort(np.stack([count[n,a],count[n,b]],1),1)
        same=(candidates==multiplicity).all(1)
        matched[n]=same.any()
        choices=np.flatnonzero(same) if same.any() else np.arange(len(a))
        k=choices[np.argmin(np.abs(np.abs(mass[n,a[choices]]-mass[n,b[choices]])-dose))]
        swap[n,groups[n,close]]=labels[n,y]
        swap[n,groups[n,y]]=labels[n,close]
        decoy[n,groups[n,a[k]]]=labels[n,b[k]]
        decoy[n,groups[n,b[k]]]=labels[n,a[k]]
    observed=data["truth"][:,None]
    swap_hits=(swap==observed)&(anchor>0)
    decoy_hits=(decoy==observed)&(anchor>0)
    assert not (swap_hits[eligible]&gold[eligible]).any()
    np.testing.assert_array_equal(decoy_hits,gold)
    return eligible,matched,swap_hits,decoy_hits


def evaluate(docs, arms):
    weights={}
    predictions={}
    for name in ("lexical","local","lexical12","oracle",*arms):
        weights[name]={}
        predictions[name]={}
        for key,row in docs.items():
            w=row["w"]
            if name=="lexical":
                pass
            elif name=="lexical12":
                base=w.copy()
                base[:,12:]=0
                mass=base.sum(1,keepdims=True)
                w=base/np.where(mass>0,mass,1.)
            elif name in arms:
                mode=name.split("/")[0]
                arm=arms[name]
                age=str(arm["checkpoint"])
                theta=[np.asarray(p[age]) for p in arm["parameters"].values()]
                w=np.mean([record_probs_np(row[mode],w,t) for t in theta],axis=0)
            weights[name][key]=w
            x=prob(row,w)
            if name=="local":
                x=row["local"]
            elif name=="oracle":
                x=row["common"]+row["coeff"]*row["hit"].any(1)
            predictions[name][key]=x

    assert np.array_equal(arms["group/token"]["checkpoint"],arms["group/representative"]["checkpoint"])
    for key in docs:
        np.testing.assert_array_equal(predictions["group/token"][key],predictions["group/representative"][key])

    fixed=predictions["lexical"]
    support={k:d["hit"].any(1) for k,d in docs.items()}
    tables={name:contrast(v,fixed,docs) for name,v in predictions.items()}
    conditional={name:contrast(v,fixed,docs,support) for name,v in predictions.items()}
    pairings={
        "group_minus_record_ordinary":(PRIMARY,CONTROL),
        "group_minus_record_token":("group/token","record/token"),
        "group_minus_record_representative":("group/representative","record/representative"),
        "record_token_minus_representative":("record/token","record/representative"),
        "group_ordinary_minus_token":(PRIMARY,"group/token"),
    }
    direct={key:contrast(predictions[a],predictions[b],docs) for key,(a,b) in pairings.items()}
    ppls={key:float(np.exp(-np.concatenate([np.log(v[k]) for k in docs]).mean())) for key,v in predictions.items()}
    seed_rows={}
    for name,arm in arms.items():
        mode=name.split("/")[0]
        age=str(arm["checkpoint"])
        seed_rows[name]={s:contrast({k:prob(d,record_probs_np(d[mode],d["w"],np.asarray(v[age])))
                                     for k,d in docs.items()},fixed,docs)
                         for s,v in arm["parameters"].items()}
    causal={}
    swaps={key:intervention(row) for key,row in docs.items()}
    for name in ("lexical",PRIMARY,CONTROL,"record/representative","group/token"):
        causes={}
        for kind in ("all","matched","unmatched","duplicate"):
            used={}
            edited={}
            sham={}
            for key,d in docs.items():
                eligible,matched,swap,decoy=swaps[key]
                mask=eligible.copy()
                if kind=="matched":
                    mask &= matched
                elif kind=="unmatched":
                    mask &= ~matched
                elif kind=="duplicate":
                    mask &= d["hit"].sum(1)>1
                w=weights[name][key]
                learned=predictions[name][key]
                p=d["common"]+d["coeff"]*(w*swap).sum(1)
                used[key]=mask
                edited[key]=p
                sham[key]=d["common"]+d["coeff"]*(w*decoy).sum(1)
                np.testing.assert_array_equal(learned,sham[key])
            raw=predictions[name]
            lex_edited={k:docs[k]["common"]+docs[k]["coeff"]*(weights["lexical"][k]*swaps[k][2]).sum(1)
                        for k in docs}
            dose=contrast(raw,edited,docs,used)
            diff=contrast({k:raw[k]*lex_edited[k] for k in docs},
                          {k:edited[k]*fixed[k] for k in docs},docs,used)
            causes[kind]=dict(swap_cost=dose,relative_cost_vs_lexical=diff,
                              decoy=contrast(raw,sham,docs,used))
        causal[name]=causes
    d_report={}
    for k,row in docs.items():
        d_report[k]=dict(targets=len(row["common"]),supported=int(support[k].sum()),receipt=row["receipt"],
                         gains={a:float(np.log(vals[k]/fixed[k]).mean()) for a,vals in predictions.items()})
    return dict(estimated=tables,direct=direct,conditional=conditional,perplexity=ppls,
                seedwise=seed_rows,intervention=causal,documents=d_report)


def run(work, fit, output):
    scoring_lock(work)
    receipt=read(work/"FIT_SEAL.json")
    assert receipt["fit"]==sha(fit) and receipt["rules"]==sha(work/"SCORE_LOCK.json")
    plan=read(work/"sources.json")
    trained=read(fit)
    assert trained["lock"]==receipt["rules"]
    assert not set(plan["domains"])&set(trained["doc_registry"]["domains"])
    summary={}
    gate={}
    for model in BACKBONES:
        data={k:load(work,model,k,v["sha256"],v["genre"]) for k,v in plan["domains"].items()}
        fits=trained["models"][model]["arms"]
        summary[model]={genre:evaluate({k:v for k,v in data.items() if v["source"]==genre or genre=="all"},fits)
                        for genre in ("press","books","all")}
        for genre in ("books","press"):
            row=summary[model][genre]
            tests=(row["estimated"][PRIMARY],row["direct"]["group_minus_record_ordinary"])
            gate[f"{model}/{genre}"]=all(t["gain"]>=.00025 and t["ci95"][0]>0 for t in tests)
    write(output,dict(summary=summary,passes=all(gate.values()),gates=gate,
                      fit=sha(fit),rules=receipt["rules"],sources=sha(work/"sources.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","fit","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.work,a.fit,a.out)
