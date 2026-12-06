"""Group-paired native and external likelihood summary with seed sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha_file

ARMS=("short","wide","affine","query","source")
SEEDS=(220517,220531,220549)
AGES=("1024","2048")


def read(path):
    return json.loads(path.read_text())


def statistics(n,y,boot,seedweights):
    original=[]
    varied=[]
    if not n.sum():
        return None
    for k in range(0,len(boot),512):
        sample=boot[k:k+512]
        sw=seedweights[:,k:k+512]
        ns=n[:,sample].sum(2)
        ys=y[:,sample].sum(2)
        for more,den,num in ((original,ns.sum(0),ys.sum(0)),
                             (varied,(ns*sw).sum(0),(ys*sw).sum(0))):
            live=den>0
            more.extend((num[live]/den[live]).tolist())
    per_seed=[float(s/c) if c else None for s,c in zip(y.sum(1),n.sum(1),strict=True)]
    return dict(mean=float(y.sum()/n.sum()),ci=np.quantile(original,[.025,.975]).tolist(),
                seed_and_group_ci=np.quantile(varied,[.025,.975]).tolist(),per_seed=per_seed)


def compare(rows):
    keys=tuple(rows[SEEDS[0],"short"]["held"]["groups"])
    rng=np.random.default_rng(709453)
    pairs=rng.integers(len(keys),size=(20000,len(keys)))
    sw=rng.multinomial(len(SEEDS),np.ones(len(SEEDS))/len(SEEDS),size=len(pairs)).T
    counts={}
    raw={}
    maps={}
    metrics={}
    for arm in ARMS:
        measure=[rows[k,arm]["held"] for k in SEEDS]
        schema=measure[0]["columns"]
        assert all(tuple(x["groups"])==keys and x["columns"]==schema for x in measure)
        a=np.array([[x["groups"][k] for k in keys] for x in measure])
        raw[arm]=a
        maps[arm]={k:i for i,k in enumerate(schema)}
        counts[arm]=a[:,:,0]
        np.testing.assert_array_equal(counts[arm],counts["short"])
        np.testing.assert_array_equal(a[:,:,1],raw["short"][:,:,1])
        z=a[:,:,maps[arm]["nll"]]
        score=statistics(counts[arm],z,pairs,sw)
        metrics[arm]=dict(nll=score,perplexity=float(np.exp(score["mean"])),
                          bits_per_byte=float(z.sum()/a[:,:,1].sum()/np.log(2)))
    compared={}
    for a,b in (("source","query"),("source","affine"),("source","short"),("source","wide"),("query","affine")):
        r=raw[b][:,:,maps[b]["nll"]]-raw[a][:,:,maps[a]["nll"]]
        compared[f"{a}_over_{b}"]=statistics(counts[a],r,pairs,sw)
    c=rows[SEEDS[0],"source"]["without_history_term"]
    if c is not None:
        map0=maps["source"]
        o=np.array([[rows[s,"source"]["without_history_term"]["groups"][k] for k in keys] for s in SEEDS])
        np.testing.assert_array_equal(o[:,:,0],counts["source"])
        delta=o[:,:,map0["nll"]]-raw["source"][:,:,map0["nll"]]
        compared["zero_history_cost"]=statistics(counts["source"],delta,pairs,sw)
    e=raw["source"]
    m=maps["source"]
    value=statistics(e[:,:,m["paired_targets"]],e[:,:,m["correct_edit_loss"]],pairs,sw)
    value["qualified_targets"]=int(e[0,:,m["paired_targets"]].sum())
    claim=compared["source_over_query"]
    return dict(targets=int(counts["short"][0].sum()),bytes=int(raw["short"][0,:,1].sum()),
         groups=len(keys),metrics=metrics,paired=compared,causal_read=value,
         sham_worst=max(rows[s,"source"]["held"]["max_sham"] for s in SEEDS),
         restore_worst=max(rows[s,"source"]["held"]["max_restore"] for s in SEEDS),
         advance=bool(claim["mean"]>=.002 and claim["ci"][0]>0 and sum(x>0 for x in claim["per_seed"])>=2))


def build(root,with_transfer):
    run=root/"run"
    seal=sha_file(run/"SEALED.json")
    native={k:{} for k in AGES}
    transfer={k:{} for k in ("book","fr")}
    curves={}
    for s in SEEDS:
        for m in ARMS:
            f=run/f"fit-{s}-{m}.json"
            fitted=read(f)
            p=read(run/f"test-{s}-{m}.json")
            assert p["seed"]==s and p["mode"]==m and p["seal"]==seal and p["parent"]==sha_file(f)
            for age in AGES:
                native[age][s,m]=p["ages"][age]
            if with_transfer:
                z=read(run/f"transfer-{s}-{m}.json")
                assert z["seed"]==s and z["mode"]==m and z["parent"]==sha_file(f)
                assert z["seal"]==sha_file(run/"TRANSFER_SEAL.json")
                for key in transfer:
                    transfer[key][s,m]=z["roles"][key]
            curves[f"{s}/{m}"]=dict(parameters=fitted["parameters"],gpu=fitted["gpu"],
                 fit={a:{**{k:v for k,v in x.items() if k!="result"},
                    "validation_nll":x["result"]["nll"],"validation_bits_per_byte":x["result"]["bits_per_byte"]}
                      for a,x in fitted["trace"].items()})
    output=dict(seal=seal,native={a:compare(x) for a,x in native.items()},fit=curves)
    if with_transfer:
        count=read(root/"count"/"result.json")
        assert count["test"]==read(run/"SEALED.json")["tape"]
        assert count["transfer"]==read(run/"TRANSFER_SEAL.json")["tape"]
        output.update(transfer={k:compare(v) for k,v in transfer.items()},count=count["reports"])
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--with-transfer",action="store_true")
    a=p.parse_args()
    a.out.write_text(json.dumps(build(a.root,a.with_transfer),indent=2,sort_keys=True,allow_nan=False)+"\n")
