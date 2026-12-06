"""Fit and audit contextual successor features on previously opened sources."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from probe import (FEATURES, PANELS, interval, materialize, numpy_data, outcome, sha,
                   sources, summarize, train)

ARMS=("control","context","permuted","outer_edit")
LAYERS=(0,2,4,6)


def centered(cos, mask):
    means=(cos*mask[...,None]).sum(1,keepdims=True)/mask.sum(1)[:,None,None]
    return np.where(mask[...,None],np.clip((cos-means)/.10,-1.,1.),0.)


def arms(d, features):
    mask = d["mask"]
    for a,b in [(features["row"],d["row"]),(features["step"],d["step"]),(features["candidate"],mask),
                (features["layers"],np.asarray(LAYERS))]:
        np.testing.assert_array_equal(a,b)
    cos = features["keys"].astype(np.float64)
    edited = features["sham"].astype(np.float64)
    raw = centered(cos[...,1:],mask)
    outer = centered(edited[...,1:],mask)
    perm = raw.copy()
    rng=np.random.default_rng(53213)
    for i,present in enumerate(mask):
        perm[i,present] = raw[i,rng.permutation(np.flatnonzero(present))]
    matrices = {k:np.concatenate([d["x"],f],axis=-1) for k,f in
                zip(ARMS,(np.zeros_like(raw),raw,perm,outer))}
    variance = lambda v:(v*v).sum(1)/mask.sum(1)[:,None]
    raw_centered = np.where(mask[...,None],cos - cos.sum(1,keepdims=True)/mask.sum(1)[:,None,None],0)
    geometry = {
        "layer_indices":list(LAYERS),"swapped_fraction":float(features["replaced"][mask].mean()),
        "mean_cosine":cos[mask].mean(0).tolist(),
        "median_within_query_cosine_sd":np.median(np.sqrt(variance(raw_centered)),axis=0).tolist(),
        "median_absolute_cosine_change_after_content_edit":np.median(np.abs(cos-edited)[features["replaced"]],axis=0).tolist(),
        "context_score_clip_rate":(np.abs(raw[mask])>=1.).mean(0).tolist(),
    }
    return matrices, geometry


def run(parent, run_dir):
    model=parent/"subword-occurrence-write/model"
    common=parent/"common-pretrained-identity"
    cross=parent/"gate-factorial"
    joint=parent/"retained-joint"
    capture_dir=common/"seed-881431"
    held=json.loads((common/"held-source.json").read_text())
    held_capture=json.loads((capture_dir/"held.json").read_text())
    dev_source=json.loads((joint/"fit-source.json").read_text())
    dev_capture=json.loads((cross/"pretrained-capture.json").read_text())
    landmark_rule=json.loads((run_dir/"landmark-receipt.json").read_text())
    assert landmark_rule["protocol"]==sha(run_dir/"PROTOCOL.md")
    assert sha(model/"tokenizer.json")=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    assert sha(model/"model.safetensors")=="e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"
    tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
    embeddings=load_file(model/"model.safetensors")["transformer.wte.weight"]
    fits, panels, geometry, weights, seals = {}, {}, {}, {}, {}
    for name in PANELS:
        dev=name=="dev"
        src=(dev_source if dev else held)["domains"][name]
        assert landmark_rule["domains"][name]["input_sha256"]==src["sha256"]
        tape=numpy_data((joint if dev else common)/f"{name}.npz",src["sha256"])
        stored=numpy_data(cross/"pretrained-dev.npz" if dev else capture_dir/f"held-{name}.npz",
                          (dev_capture if dev else held_capture)["domains"][name]["sha256"])
        if not dev:
            np.testing.assert_array_equal(np.repeat(tape["groups"],64),stored["groups"])
        logp=stored["logp"] if dev else -stored["initial_plain"]
        local=np.exp(logp.astype(np.float64).reshape(-1,64))
        data=materialize(tape,local,sources(parent,name,tokenizer,held),embeddings)
        receipt=run_dir/f"features-{name}.json"
        feat=json.loads(receipt.read_text())
        assert feat["domain"]==name and feat["input_sha256"]==landmark_rule["domains"][name]["sha256"]
        assert feat["code_sha256"]==sha(run_dir/"capture_states.py")
        features=numpy_data(run_dir/f"features-{name}.npz",feat["sha256"])
        seals[name]=sha(receipt)
        matrices,geometry[name]=arms(data,features)
        ix=np.arange(len(data["row"]))
        preds={"fixed":outcome(np.zeros(data["x"].shape[-1]),data["x"],data,ix)}
        for key,x in matrices.items():
            if dev:
                pred=np.empty((len(ix),3))
                weights[key]={}
                for group in sorted(set(data["group"])):
                    test=data["group"]==group
                    fit=train(x,data,ix[~test])
                    weights[key][group]=fit.tolist()
                    pred[test]=outcome(fit,x,data,ix[test])
                preds[key]=pred
                fits[key]=train(x,data,ix)
            else:
                preds[key]=outcome(fits[key],x,data,ix)
        panels[name]=summarize(data,preds)

    sections=(("dev",("dev",)),("england",("england",)),("books",("vanloon","washington")))
    contrasts={}
    for tag,domains in sections:
        panel=[panels[name] for name in domains]
        n=sum(p["targets"] for p in panel)
        contrasts[tag]={}
        for arm, baseline in [("context",k) for k in ("fixed","control","permuted","outer_edit")] + [("control","fixed")]:
            gain=sum(p["targets"]*(p["arms"][arm]["gain"]-p["arms"][baseline]["gain"]) for p in panel)/n
            contrasts[tag][f"{arm}_over_{baseline}"]={"gain":gain,"ci95":interval(panel,arm,baseline)}
    dev=contrasts["dev"]
    criterion={
        "practical_dev_gain":dev["context_over_control"]["gain"]>=.00025,
        "dev_lower_bound_positive":dev["context_over_control"]["ci95"][0]>0,
        "dev_point_gain_over_shams":all(dev[f"context_over_{k}"]["gain"]>0 for k in ("permuted","outer_edit")),
        "opened_source_gain":all(contrasts[k]["context_over_control"]["gain"]>0 for k in ("england","books")),
    }
    return dict(protocol=sha(run_dir/"PROTOCOL.md"),feature_receipts=seals,advance=all(criterion.values()),
                decision=criterion,geometry=geometry,panels=panels,contrasts=contrasts,
                feature_order=(*FEATURES,"centered_cosine_2","centered_cosine_4","centered_cosine_6"),
                fit_weights={k:v.tolist() for k,v in fits.items()}, loo_weights=weights)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.write_text(json.dumps(run(args.prior_root,args.run),indent=2,sort_keys=True)+"\n")
