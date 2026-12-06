"""Estimate paired source effects, crossed contributions, and fixed backoff decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from aggregate import paired
from score_cross import DOMAINS
from train import SEEDS, sha, write

CELLS=("ii","ir","ri","rr")
READS=("fresh","independent","retained","backoff")
STRATA=("all","support","joint_correct","different_record_only")


def panel(effects, data, subset):
    group=data[0]["groups"]
    selected=np.ones(len(group),dtype=bool) if subset=="all" else data[0][subset]
    if subset!="all":
        for row in data[1:]:
            np.testing.assert_array_equal(row[subset],selected)
    _, inverse=np.unique(group[selected],return_inverse=True)
    return np.bincount(inverse),np.stack([np.bincount(inverse,weights=v[selected]) for v in effects])


def vector(data, tag, kind):
    if kind=="correction":
        return data[f"{tag}_retained"]-data[f"{tag}_backoff"]
    if kind=="backoff_over_independent":
        return data[f"{tag}_independent"]-data[f"{tag}_backoff"]
    if kind=="hard_identity":
        return data[f"{tag}_independent"]-data[f"{tag}_retained"]
    raise ValueError(kind)


def component(data, which):
    ii,ir,ri,rr=[data[f"{tag}_independent"] for tag in CELLS]
    decoder=((ii-ri)+(ir-rr))/2
    cache=((ii-ir)+(ri-rr))/2
    np.testing.assert_allclose(decoder+cache,ii-rr,atol=1e-14,rtol=0)
    return {"decoder":decoder,"cache":cache,"interaction":(ii-ri)-(ir-rr),"total":ii-rr}[which]


def combine(data, pretrained):
    cells=("pp",) if pretrained else CELLS
    observations=[]
    for domain in data:
        for row in domain:
            for cell in cells:
                for read in READS:
                    if not np.isfinite(row[f"{cell}_{read}"]).all():
                        raise ValueError("nonfinite loss")
        observations.append(domain)
    summary={}
    for effect in ("correction","backoff_over_independent","hard_identity"):
        summary[effect]={}
        for cell in (*cells,"average"):
            summary[effect][cell]={k:paired([
                panel([np.mean([vector(row,slot,effect) for slot in
                                (cells if cell=="average" else (cell,))],axis=0)
                       for row in domain],domain,k) for domain in observations]) for k in STRATA}
    if not pretrained:
        summary["independent_cross"]={name:paired([
            panel([component(row,name) for row in domain],domain,"all") for domain in observations])
            for name in ("decoder","cache","interaction","total")}
    keys=[f"{cell}_{r}" for cell in cells for r in READS]
    keys += ["p_plain"] if pretrained else ["independent_plain","retained_plain"]
    all_nll={key:[float(np.concatenate([domain[seed][key] for domain in observations]).mean(dtype=np.float64))
                  for seed in range(len(observations[0]))] for key in keys}
    summary["nll"]=all_nll
    summary["perplexity"]={key:float(np.exp(np.mean(nll))) for key,nll in all_nll.items()}
    geometry=[]
    for s in range(len(observations[0])):
        cat=lambda k:np.concatenate([d[s][k] for d in observations])
        support=cat("support")
        row={"active_fraction":float(support.mean()),
             "mean_gate":{cell:float(cat(f"{cell}_gate").mean()) for cell in cells},
             "record_kl":{cell:float(cat(f"{cell}_record_kl")[support].mean()) for cell in cells}}
        if not pretrained:
            valid=cat("weight_valid")
            row.update(mean_weight_tv=float(cat("weight_tv")[valid].mean()),
                       top_choice_fraction=float(cat("weight_rank_change")[valid].mean()))
        geometry.append(row)
    summary["geometry"]=geometry
    return summary


def evaluate(root):
    lock=sha(root/"lock.json")
    kinds=("pretrained",*(str(n) for n in SEEDS))
    results={name:[] for name in kinds}
    receipts={}
    for arm in kinds:
        loc=root/f"{arm}-score.json"
        receipt=json.loads(loc.read_text())
        receipts[arm]=sha(loc)
        if receipt["lock"]!=lock or receipt["code"]!=sha(Path(__file__).with_name("score_cross.py")):
            raise ValueError("changed scoring stage")
        for name in DOMAINS:
            f=root/f"{arm}-{name}.npz"
            if sha(f)!=receipt["domains"][name]["sha256"]:
                raise ValueError("crossed output differs from receipt")
            with np.load(f) as arrays:
                data=dict(arrays)
            if len(data["groups"])!=receipt["domains"][name]["targets"]:
                raise ValueError("crossed denominator changed")
            results[arm].append(data)
    for i in range(len(DOMAINS)):
        for arm in kinds[1:]:
            np.testing.assert_array_equal(results[arm][i]["groups"],results["pretrained"][i]["groups"])
    groups={name:(i,) for i,name in enumerate(DOMAINS)}
    groups["books"]=(1,2,3)
    crossed={n:combine([[results[str(seed)][i] for seed in SEEDS] for i in group],False)
             for n,group in groups.items()}
    pretrained={n:combine([[results["pretrained"][i]] for i in group],True) for n,group in groups.items()}
    decisions={}
    for name in ("canada","books"):
        panel_=crossed[name]
        practical=panel_["correction"]["average"]["all"]
        tail=panel_["correction"]["average"]["different_record_only"]
        decisions[name]={"gain_and_source_interval":practical["gain"]>=.001 and practical["ci95"][0]>0,
                         "each_seed_positive":min(practical["by_seed"])>0,
                         "beats_independent":panel_["backoff_over_independent"]["average"]["all"]["gain"]>0,
                         "tail_reduction":tail["gain"]>=.1}
    write(root/"summary.json",{"crossed":crossed,"pretrained":pretrained,"decisions":decisions,
                              "advance":all(all(v.values()) for v in decisions.values()), "receipts":receipts})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    evaluate(p.parse_args().root)
