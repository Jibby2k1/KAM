"""Open the frozen held sources only after the matching fit has been sealed."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_width import gain, held_risk, load, predict, registry, sha, write


def estimate(vectors):
    values = np.asarray([[len(x),x.sum()] for x in vectors])
    sampled = values[np.random.default_rng(427851).integers(len(values), size=(10000,len(values)))].sum(1)
    ci = np.quantile(sampled[:,1]/sampled[:,0],[.025,.975]).tolist()
    return dict(gain=float(values[:,1].sum()/values[:,0].sum()), ci95=ci,
                documents=len(values), targets=int(values[:,0].sum()))


def curve(rows, width_score, fractions=(0.,.25,.5,.75,.9,1.)):
    x = np.concatenate([d["x"][:,width_score] for d in rows.values()])
    g = np.concatenate([gain(1.,d["pn"],d["pw"]) for d in rows.values()])
    hit = np.concatenate([d["new_hit"] for d in rows.values()])
    index = np.argsort(x, kind="stable")
    out = []
    for lo,hi in zip(fractions[:-1],fractions[1:]):
        take = index[int(lo*len(x)):int(hi*len(x))]
        out.append(dict(count=len(take), mean=float(x[take].mean()), new_hit=float(hit[take].mean()),
                        wide_minus_narrow=float(-g[take].mean()),
                        range=[float(x[take].min()), float(x[take].max())]))
    return out


def evaluate(rows, fit):
    alpha = {k:np.mean([predict(f,d["x"]) for f in fit["fits"].values()],axis=0) for k,d in rows.items()}
    per_seed = {s:{k:predict(f,d["x"]) for k,d in rows.items()} for s,f in fit["fits"].items()}
    sham = {k:np.mean([predict(f,d["x"]) for f in fit["sham"].values()],axis=0) for k,d in rows.items()}
    arm = {
        "narrow": {k:1. for k in rows},
        "equal": {k:.5 for k in rows},
        "constant": {k:fit["constant"] for k in rows},
        "learned": alpha, "sham": sham,
        "oracle": {k:d["pn"]>d["pw"] for k,d in rows.items()},
        **{f"learned_{seed}":p for seed,p in per_seed.items()},
    }
    values = {name:{k:gain(p[k],d["pn"],d["pw"]) for k,d in rows.items()} for name,p in arm.items()}
    stats = {name:estimate(list(v.values())) for name,v in values.items()}
    for base in ("constant","sham"):
        stats[f"learned_minus_{base}"] = estimate([values["learned"][k]-values[base][k] for k in rows])
    ppl = {}
    for label in ("local","narrow","wide","learned"):
        scores=[]
        for k,d in rows.items():
            o = d["local"] if label=="local" else np.log(d["pw"])
            if label in ("narrow","learned"):
                o = o + values[label][k]
            scores.append(o)
        ppl[label]=float(np.exp(-np.concatenate(scores).mean()))
    parts = {}
    for kind in ("new_hit","existing_dilution","existing_enriched","unchanged_no_hit"):
        staged=[]
        for k,d in rows.items():
            if kind=="new_hit":
                keep=d["new_hit"]
            elif kind=="unchanged_no_hit":
                keep=~(d["new_hit"] | d["old_hit"])
            else:
                direction=(d["pw"]>d["pn"]) if kind=="existing_enriched" else (d["pw"]<d["pn"])
                keep=d["old_hit"] & direction
            staged.append((int(keep.sum()),float(values["learned"][k][keep].sum())))
        parts[kind]=dict(count=sum(a for a,b in staged), gain_sum=sum(b for a,b in staged))
    file_rows = {k:dict(targets=len(d["pn"]), width_gain=float(-values["narrow"][k].mean()),
                        learned_gain=float(values["learned"][k].mean()), capture=d["capture"])
                 for k,d in rows.items()}
    risk=held_risk(rows, alpha,[v["cutoff"] for v in fit["snapshots"][-1]["risk"]])
    return dict(estimated=stats, perplexity=ppl, documents=file_rows, components=parts, risk=risk,
                geometry={key:curve(rows,fit["features"].index(key)) for key in
                          ("current_direction_l2","wide_minus_narrow_local_agreement","appended_unseen_weight")})


def run(work, frozen, out):
    spec = registry(work)
    fitted = json.loads(frozen.read_text())
    assert fitted["lock"]==sha(work/"SCORE_LOCK.json")
    seal = json.loads((work/"FIT_SEAL.json").read_text())
    assert seal["fit"]==sha(frozen) and seal["lock"]==fitted["lock"]
    assert all(spec[k]["role"]!="held" for rec in fitted["models"].values() for k in rec["used_capture_receipts"])
    roster_path = work/"HOLDOUT_SEAL.json"
    roster = json.loads(roster_path.read_text())
    revised = work/"replacement"
    original_audit = work/"historical-overlap.json"
    replacement_audit = revised/"historical-overlap.json"
    assert roster["old_audit"]==sha(original_audit)
    assert roster["new_audit"]==sha(replacement_audit)
    assert roster["new_lock"]==sha(revised/"CAPTURE_LOCK.json")
    assert roster["amendment"]==sha(work/"HOLDOUT_AMENDMENT.md")
    historic = json.loads(original_audit.read_text())
    updated = json.loads(replacement_audit.read_text())
    assert historic["sources"]==sha(work/"sources.json")
    assert updated["sources"]==sha(revised/"sources.json")
    assert json.loads((revised/"CAPTURE_LOCK.json").read_text())["sources"]==updated["sources"]
    replacement_spec = json.loads((revised/"sources.json").read_text())["domains"]
    excluded={k for k,v in historic["comparisons"].items() if v["historical_overlap"]}
    assert sorted(excluded)==roster["dropped"]
    extra={k:v for k,v in replacement_spec.items() if v["role"]=="held"}
    assert sorted(extra)==roster["added"] and len(extra)==len(excluded)
    assert set(extra)==set(updated["comparisons"])
    assert not any(v["historical_overlap"] for v in updated["comparisons"].values())
    result={}
    for model, fit in fitted["models"].items():
        captured={k:load(work,model,k,v) for k,v in spec.items() if v["role"]=="held" and k not in excluded}
        captured.update({k:load(revised,model,k,v) for k,v in extra.items()})
        result[model]={genre:evaluate({k:v for k,v in captured.items() if genre=="all" or v["genre"]==genre},fit)
                       for genre in ("press","books","all")}
    decisions={}
    for model,row in result.items():
        for genre in ("books","press"):
            v=row[genre]["estimated"]["learned"]
            decisions[f"{model}/{genre}"]=v["gain"]>=.00025 and v["ci95"][0]>0
    write(out, dict(summary=result, decisions=decisions, passes=all(decisions.values()),
                    fit=sha(frozen), lock=fitted["lock"], holdout=sha(roster_path)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("frozen",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.frozen,a.out)
