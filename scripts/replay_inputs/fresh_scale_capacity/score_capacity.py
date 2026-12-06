"""Score the frozen scale repair and crossed current/retained cache capacities."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from analyze_gate import G, ETA, readings, tape_distribution
from prepare_capacity import PANELS, docs
from probe import materialize, numpy_data, outcome, sha, summarize
from score_states import centered
from train_regimes import SEEDS, STEPS, effect, prediction

CELLS=((12,12),(24,12),(12,24),(24,24))
COHORTS={"transcripts":("rba",),"books":("adams","twain","jacobs")}


def key(c,r):
    return f"{c}_{r}"


def group_delta(groups,numerator,denominator):
    delta=np.log(numerator/denominator)
    return {g:[int((groups==g).sum()*delta.shape[1]),float(delta[groups==g].sum())]
            for g in sorted(set(groups))}


def capacity_bounds(groups,contrast):
    rng=np.random.default_rng(781245)
    num,den=np.zeros(10000),np.zeros(10000)
    total,n=0.,0.
    for p in groups:
        a=np.asarray(list(p[contrast].values()))
        draw=rng.integers(len(a),size=(len(num),len(a)))
        num+=a[draw,1].sum(-1)
        den+=a[draw,0].sum(-1)
        total+=a[:,1].sum()
        n+=a[:,0].sum()
    return dict(gain=float(total/n),ci95=np.quantile(num/den,[.025,.975]).tolist(),targets=int(n))


def distribution(tape,local):
    d=tape_distribution(tape)
    fresh,retained,_,gate=readings(local,local,d,G[0],ETA[0])
    return dict(fresh=fresh,fixed=retained,gate=gate,hard=d["hard"],
                first=int((d["mass"]>0).sum()),joint=int(d["joint_correct"].sum()))


def basis(d, capture, width, scale):
    # Ambiguous rows for 12 records remain ambiguous in the nested 24-bank.
    rows=d["row"]*64+d["step"]
    wide=capture["row"]*64+capture["step"]
    matches=np.searchsorted(wide,rows)
    np.testing.assert_array_equal(wide[matches],rows)
    mask=capture["mask"][matches,:width]
    np.testing.assert_array_equal(mask,d["mask"])
    raw=capture["cosine"][matches,:width].astype(np.float64)
    x=d["x"]
    return {"lexical":np.concatenate([x,np.zeros_like(raw)],axis=-1),
            "raw":np.concatenate([x,centered(raw,mask)],axis=-1),
            "scaled":np.concatenate([x,centered(raw*scale,mask)],axis=-1)}


def score_panel(panel, tapes, text, local, capture, emb, scale, source, native, name):
    raw={n:distribution(tape,local) for n,tape in tapes.items()}
    parts={n:materialize(tape,local,text,emb) for n,tape in tapes.items()}
    x={n:basis(parts[n],capture,n,scale) for n in parts}
    base=raw[12]["fixed"]
    all_groups=tapes[12]["groups"]
    fixed={}
    stats={}
    scores={}
    by_group={}
    for c,r in CELLS:
        cell=key(c,r)
        rr=raw[r]
        f=raw[c]["fresh"]
        prob=(1-rr["gate"])*f+rr["gate"]*rr["hard"]
        if c==r:
            np.testing.assert_array_equal(prob,rr["fixed"])
        d={**parts[r],"full":prob}
        d["base"] = ((1-rr["gate"])*f)[d["row"],d["step"]]
        features=x[r]
        ix=np.arange(len(d["row"]))
        by_group[cell]=group_delta(all_groups,prob,base)
        fixed[cell]=prob
        stats[cell]=dict(fixed_ppl=float(np.exp(-np.log(prob).mean())),current_first_hits=raw[c]["first"],
                         retained_joint_hits=rr["joint"],eligible=int(d["right"].any(-1).sum()))
        fits={s:{} for s in SEEDS}
        for seed in SEEDS:
            sh=source["seeds"][str(seed)]["all"]
            nh=native["fit"][str(seed)] if name=="neo" else sh
            y={"fixed":outcome(np.zeros(10),features["lexical"],d,ix)}
            for tag,fm,arm,history,sham in [
                ("lexical","lexical","lexical",sh,False),
                ("raw","raw","full",sh,False),
                ("scaled","scaled","full",sh,False),
                ("scaled_sham","scaled","full",sh,True),
                ("native_lexical","lexical","lexical",nh,False),
                ("native","raw","full",nh,False),
                ("native_sham","raw","full",nh,True),
            ]:
                a=features[fm]
                d["matrices"]={"full":a,"short":a,"lexical":a,"product":a}
                y[tag]=prediction(d,ix,history,STEPS[-1],arm,"full",sham)
            fits[seed][panel]=summarize(d,y)
        scores[cell]=fits
    by_group["interaction"]={}
    for g in by_group["12_12"]:
        a=by_group
        n=a["12_12"][g][0]
        by_group["interaction"][g]=[n,a["24_24"][g][1]-a["24_12"][g][1]-a["12_24"][g][1]]
    return scores,by_group,stats


def main(base,regime,port,work):
    lockfile=work/"LOCK.json"
    lock=json.loads(lockfile.read_text())
    receipt=work/"source-receipt.json"
    manifest=json.loads(receipt.read_text())
    checks=(("protocol",work/"PROTOCOL.md"),("distil_fit",regime/"fit-lock.json"),("neo_fit",port/"neo-fit-lock.json"),
            ("scale",port/"rescale-audit.json"),("roster",work/"roster.json"),("optimizer",regime/"train_regimes.py"))
    assert manifest["lock"]==sha(lockfile) and all(lock[k]==sha(p) for k,p in checks)
    origin=json.loads((regime/"fit-lock.json").read_text())
    neo=json.loads((port/"neo-fit-lock.json").read_text())
    scales=np.asarray(json.loads((port/"rescale-audit.json").read_text())["multiplier"])
    assert scales.shape==(3,) and np.all(scales>0)
    model=base/"subword-occurrence-write/model"
    assert sha(model/"model.safetensors")==lock["models"]["distil"]["model.safetensors"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    emb=load_file(model/"model.safetensors")["transformer.wte.weight"]
    roster=json.loads((work/"roster.json").read_text())
    scored={k:{key(c,r):{s:{} for s in SEEDS} for c,r in CELLS} for k in ("distil","neo")}
    fixed={k:{} for k in scored}
    stats={k:{} for k in scored}
    captures={k:{} for k in scored}
    for panel in PANELS:
        m=manifest["domains"][panel]
        assert all(sha(work/"raw"/f)==h for f,h in m["raw"].items())
        tapes={12:numpy_data(work/f"{panel}.npz",m["sha256"]),24:numpy_data(work/f"wide-{panel}.npz",m["wide"])}
        text=docs(work/"raw",tok,roster,panel)
        for name in scored:
            p=work/f"{name}-{panel}.json"
            capture=json.loads(p.read_text())
            assert capture["source_receipt"]==sha(receipt) and capture["lock"]==sha(lockfile)
            n=numpy_data(work/f"{name}-{panel}.npz",capture["arrays"])
            local=np.exp(n["logp"].astype(np.float64))
            captures[name][panel]=sha(p)
            sc,delta,b=score_panel(panel,tapes,text,local,n,emb,scales if name=="neo" else np.ones(3),
                                   origin,neo,name)
            fixed[name][panel]=delta
            stats[name][panel]=b
            for k,v in sc.items():
                for s,t in v.items():
                    scored[name][k][s].update(t)
    contrasts=(("scale_over_raw","scaled","raw"),("scale_over_lexical","scaled","lexical"),
               ("scale_over_sham","scaled","scaled_sham"),("native_over_lexical","native","native_lexical"),
               ("native_over_sham","native","native_sham"),("raw_over_lexical","raw","lexical"))
    effects={name:{cell:{group:{desc:effect(scored[name][cell],p,(a,),(b,)) for desc,a,b in contrasts}
                        for group,p in COHORTS.items()} for cell in scored[name]} for name in scored}
    wider={m:{g:{cell:capacity_bounds([fixed[m][d] for d in p],cell)
                    for cell in (*scored[m],"interaction")}
                for g,p in COHORTS.items()} for m in scored}
    decision={}
    for g in COHORTS:
        v=effects["neo"]["12_12"][g]
        u=wider["distil"][g]["24_12"]
        decision[g]={"scale":v["scale_over_raw"]["gain"]>=.00010 and v["scale_over_lexical"]["gain"]>=.00025
                     and min(v["scale_over_raw"]["ci95"][0],v["scale_over_lexical"]["ci95"][0])>0.
                     and min(v["scale_over_lexical"]["by_seed"]+v["scale_over_sham"]["by_seed"])>0.,
                     "capacity":u["gain"]>=.001 and u["ci95"][0]>0.}
    return dict(lock=sha(lockfile),source_receipt=sha(receipt),scorer=sha(Path(__file__)),captures=captures,
                decision=decision,effects=effects,capacity=wider,stats=stats,scores=scored,fixed_groups=fixed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("regime",type=Path)
    p.add_argument("port",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(main(a.base,a.regime,a.port,a.work),indent=2,sort_keys=True)+"\n")
