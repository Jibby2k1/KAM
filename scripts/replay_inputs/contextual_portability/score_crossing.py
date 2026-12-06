"""Cross frozen contextual geometry and local likelihood sources."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer
import torch

from prepare_transfer import new_docs
from probe import materialize, numpy_data, outcome, sha, sources, summarize
from score_states import centered
from train_regimes import SEEDS, STEPS, effect, prediction, train

PAIRS=(("distil","distil"),("neo","distil"),("distil","neo"),("neo","neo"))
PANELS=("ecb","dubois","keller")


def report_geometry(views, mask):
    r={}
    for i,(k,j) in enumerate(zip((2,4,6),(4,8,12))):
        a,b=(s[...,i].astype(np.float64) for s in views)
        arms=mask[...,None]&mask[...,None,:]&np.triu(np.ones((mask.shape[-1],)*2,dtype=bool),1)
        da=a[...,None]-a[...,None,:]
        db=b[...,None]-b[...,None,:]
        valid=arms & (np.abs(da)>1e-8) & (np.abs(db)>1e-8)
        eligible=valid.any((1,2))
        agree=(da*db>0)&valid
        hit=agree.sum((1,2))[eligible]/valid.sum((1,2))[eligible]
        sd=[]
        for x in (a,b):
            mean=(x*mask).sum(-1)/mask.sum(-1)
            variance=(((x-mean[:,None])*mask)**2).sum(-1)/mask.sum(-1)
            sd.append(float(np.median(np.sqrt(variance))))
        r[f"{k}/{j}"]=dict(pairs=int(valid.sum()),eligible_rows=int(eligible.sum()),rank_agreement=float(hit.mean()),
                          median_within_list_sd=sd)
    return r


def data_for(base,r,work,domain,tok,emb):
    inputs=json.loads((work/"inputs.json").read_text())
    spec=inputs[domain]
    dev=domain=="dev"
    capture=work/f"neo-{domain}.json"
    receipt=json.loads(capture.read_text())
    assert receipt["lock"]==sha(work/"LOCK.json") and receipt["data"]==spec
    neo=numpy_data(work/f"neo-{domain}.npz",receipt["sha256"])
    tape=numpy_data(work/f"stage/tape-{domain}.npz",spec["tape"])
    if dev:
        direct=base/"gate-factorial"
        rc=json.loads((direct/"pretrained-capture.json").read_text())
        lp=numpy_data(direct/"pretrained-dev.npz",rc["domains"]["dev"]["sha256"])["logp"]
        old=json.loads((base/"common-pretrained-identity/held-source.json").read_text())
        docs=sources(base,domain,tok,old)
        root=r
    else:
        root=r/"transfer"
        rc=json.loads((root/f"local-{domain}.json").read_text())
        assert rc["tape"]==spec["tape"]
        lp=numpy_data(root/f"local-{domain}.npz",rc["sha256"])["logp"]
        roster=json.loads((root/"roster.json").read_text())
        docs=new_docs(root/"raw",tok,roster,domain)
    old=json.loads((root/f"capture-{domain}.json").read_text())
    assert old["input"]==spec["landmarks"]
    distil=numpy_data(root/f"capture-{domain}.npz",old["sha256"])
    for key in ("row","step","mask"):
        np.testing.assert_array_equal(neo[key],distil[key])
    cos={"distil":distil["full"].astype(np.float64)[...,1:],"neo":neo["cosine"].astype(np.float64)}
    plain={"distil":np.exp(lp.astype(np.float64)),"neo":np.exp(neo["logp"].astype(np.float64))}
    out={k:materialize(tape,value,docs,emb) for k,value in plain.items()}
    x=out["distil"]["x"]
    np.testing.assert_array_equal(x,out["neo"]["x"])
    for k in out:
        np.testing.assert_array_equal(out[k]["mask"],neo["mask"])
        np.testing.assert_array_equal(out[k]["row"],neo["row"])
        np.testing.assert_array_equal(out[k]["step"],neo["step"])
    matrices={k:np.concatenate([x,centered(v,neo["mask"])],axis=-1) for k,v in cos.items()}
    matrices["lexical"]=np.concatenate([x,np.zeros_like(cos["neo"])],axis=-1)
    return out,matrices,report_geometry((cos["distil"],cos["neo"]),neo["mask"]),sha(capture)


def run(base,r,work,fit_only=False):
    lock=json.loads((work/"LOCK.json").read_text())
    assert sha(work/"PROTOCOL.md")==lock["protocol"] and sha(work/"inputs.json")==lock["inputs"]
    assert sha(r/"fit-lock.json")==lock["source_fit"] and sha(r/"transfer/results.json")==lock["source_results"]
    assert sha(r/"train_regimes.py")==lock["optimizer"]
    assert sha(work/"tokenizer-parity.json")==lock["tokenizer_parity"]
    model=base/"subword-occurrence-write/model"
    old=json.loads((r/"transfer/fit-lock.json").read_text())
    assert sha(model/"tokenizer.json")==old["tokenizer"]
    assert sha(model/"model.safetensors")==old["model_weights"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    emb=load_file(model/"model.safetensors")["transformer.wte.weight"]
    src=json.loads((r/"fit-lock.json").read_text())
    original=json.loads((r/"transfer/results.json").read_text())
    native=work/"neo-fit-lock.json"
    if not native.exists():
        d,x,geometry,source=data_for(base,r,work,"dev",tok,emb)
        data=d["neo"]
        data["matrices"]={"full":x["neo"],"short":x["neo"],"product":x["lexical"],"lexical":x["lexical"]}
        batches={str(seed):train(data,np.arange(len(data["row"])),seed) for seed in SEEDS}
        native.write_text(json.dumps(dict(fit=batches,training_inputs=source,geometry=geometry,
                                          protocol=lock["protocol"],scorer=sha(Path(__file__))),
                                     indent=2,sort_keys=True)+"\n")
    fit=json.loads(native.read_text())
    assert fit["protocol"]==lock["protocol"] and fit["scorer"]==sha(Path(__file__))
    if fit_only:
        return dict(native_fit=sha(native))
    by={name:{seed:{} for seed in SEEDS} for name in ("distil_distil","neo_distil","distil_neo","neo_neo","native")}
    geometries={"dev":fit["geometry"]}
    seals={}
    for panel in PANELS:
        inp,x,geom,seal=data_for(base,r,work,panel,tok,emb)
        geometries[panel]=geom
        seals[panel]=seal
        for key,local in PAIRS+(("native","neo"),):
            context="neo" if key=="native" else key
            arm="native" if key=="native" else f"{key}_{local}"
            data=inp[local]
            data["matrices"]={"full":x[context],"short":x[context],"product":x["lexical"],"lexical":x["lexical"]}
            ix=np.arange(len(data["row"]))
            for seed in SEEDS:
                h=fit["fit"][str(seed)] if key=="native" else src["seeds"][str(seed)]["all"]
                pred=dict(lexical=prediction(data,ix,h,STEPS[-1],"lexical","full"),
                          full=prediction(data,ix,h,STEPS[-1],"full","full"),
                          shuffled=prediction(data,ix,h,STEPS[-1],"full","full",True),
                          fixed=outcome(np.zeros(10),x["lexical"],data,ix))
                out=summarize(data,pred)
                if arm=="distil_distil":
                    np.testing.assert_equal(out["arms"]["full"],original["panels"][str(seed)][panel]["arms"]["full_full"])
                by[arm][seed][panel]=out
    panels={"ecb":("ecb",),"books":("dubois","keller")}
    effects={k:{name:{desc:effect(z,sites,(t,),(c,)) for desc,t,c in
                       (("full_over_lexical","full","lexical"),("full_over_shuffled","full","shuffled"),
                        ("full_over_fixed","full","fixed"))}
                for name,sites in panels.items()} for k,z in by.items()}
    decision={}
    for name,views in effects.items():
        decision[name]={}
        for panel,val in views.items():
            l=val["full_over_lexical"]
            s=val["full_over_shuffled"]
            decision[name][panel]=l["gain"]>=.00025 and l["ci95"][0]>0 and min(l["by_seed"])>0 and min(s["by_seed"])>0
    return dict(decision=decision,contrasts=effects,geometry=geometries,captures=seals,
                native_fit=sha(native),panels=by)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("regimes",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fit-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.write_text(json.dumps(run(a.base,a.regimes,a.work,a.fit_only),indent=2,sort_keys=True)+"\n")
