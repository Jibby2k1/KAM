#!/usr/bin/env python3
"""Fit joint-interaction and nuisance terms directly on frozen E5 binding features."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-evidence-binding-joint-loss-v1"
PENALTIES = (0., .02, .1, 1., 4.)
RIDGES = (1e-8,1e-6,1e-4,.002,.02,.2,2.)
PANELS = ("hotpot-unseen-train","twowiki-controlled","test","native","twowiki-native")
FROZEN_SCALE = 20.


def parents(work):
    manifest=work/"frozen/binding-manifest.json"
    encoded=work/"encoded.json"
    raw=read(encoded)
    assert raw["binding_manifest_sha256"]==digest(manifest)
    assert {label:raw["inputs"][label]["groups"] for label in ("train","validation")}=={"train":768,"validation":160}
    return read(manifest),raw,{p.stem:digest(p) for p in (manifest,encoded)}


def features(work,panel,info,include_labels):
    path=work/"features"/f"{panel}.npz"
    stamp=info["inputs"][panel]
    assert digest(path)==stamp["feature_sha256"]
    with np.load(path,allow_pickle=False) as source:
        query=source["query"].astype(np.float64)
        keys=source["keys"].astype(np.float64)
        assert len(query)==len(keys)==stamp["groups"]
        assert query.shape[-1]==keys.shape[-1]==384 and keys.shape[1]==2
        labels=(source["labels"].copy() if include_labels else None)
        if not include_labels:
            assert "labels" not in source.files
    assert np.isfinite(query).all() and np.isfinite(keys).all()
    return query,keys[:,0]-keys[:,1],labels


def score(query,keys,weight=None):
    transform=FROZEN_SCALE*query if weight is None else FROZEN_SCALE*query+query@weight
    return np.einsum("nvd,nd->nv",transform,keys)


def signed_metrics(signed):
    point=signed>0
    return {"complete":float(point.all(axis=1).mean()),"point":float(point.mean()),
            "positive_joint":float((signed.mean(axis=1)>0).mean()),
            "mean_nuisance_abs":float(np.abs(signed-signed.mean(axis=1,keepdims=True)).mean()),
            "mean_log_loss":float(np.logaddexp(0,-signed).mean())}


def fixture(query,keys,labels):
    rng=np.random.default_rng(61597)
    weight=rng.normal(size=(query.shape[-1],query.shape[-1]))/20
    oriented=np.asarray(1-2*labels)*score(query,keys,weight)
    center=oriented.mean(axis=1)
    direct=np.square(oriented-1.).mean(axis=1)
    decomposed=np.square(center-1.)+np.square(oriented-center[:,None]).mean(axis=1)
    error=float(np.max(np.abs(direct-decomposed)))
    assert np.allclose(direct,decomposed,rtol=1e-13,atol=1e-13)
    return error


def design(raw,keys,labels,penalty):
    n,v,w=raw.shape
    assert v==4
    q=(1-2*labels)[...,None]*raw
    center=q.mean(axis=1)
    if penalty==0.:
        return center,keys,np.ones(n)
    nuisance=(q-center[:,None])*.5*np.sqrt(penalty)
    joined=np.concatenate((center,nuisance.reshape(n*v,w)))
    k=np.concatenate((keys,keys.repeat(v,axis=0)))
    return joined,k,np.r_[np.ones(n),np.zeros(n*v)]


def fit(work):
    _,info,identity=parents(work)
    q,k,gold=features(work,"train",info,True)
    dv,dk,dgold=features(work,"validation",info,True)
    assert q.shape[1]==dv.shape[1]==4
    error=fixture(q[:8],k[:8],gold[:8])
    started=perf_counter()
    # The prior per-view objective used unscaled rows and their mean Gram
    # diagonal. Dividing each row by sqrt(4) divides that diagonal by four.
    scale=float(np.mean(np.square(q).sum(axis=-1)*np.square(k).sum(axis=-1)[:,None]))/4
    assert scale>0
    data={}
    arrays={}
    for penalty in PENALTIES:
        features_q,features_k,target=design(q,k,gold,penalty)
        wanted=target-FROZEN_SCALE*np.einsum("nd,nd->n",features_q,features_k)
        kernel=(features_q@features_q.T)*(features_k@features_k.T)
        diagonal=kernel.diagonal().copy()
        for ridge in RIDGES:
            np.fill_diagonal(kernel,diagonal+ridge*scale)
            factor=cho_factor(kernel,lower=True,check_finite=False)
            dual=cho_solve(factor,wanted,check_finite=False)
            residual=float(np.linalg.norm(kernel@dual-wanted)/np.linalg.norm(wanted))
            assert residual<1e-5
            w=features_q.T@(dual[:,None]*features_k)
            stamp=f"r{ridge:g}-p{penalty:g}"
            data[stamp]={"penalty":penalty,"ridge":ridge,"parameter_norm":float(np.linalg.norm(w)),
                "linear_residual":residual,"training":signed_metrics((1-2*gold)*score(q,k,w)),
                "validation":signed_metrics((1-2*dgold)*score(dv,dk,w))}
            arrays[stamp]=w

    def criteria(stamp):
        r=data[stamp]
        m=r["validation"]
        return (-m["positive_joint"],-m["complete"],m["mean_log_loss"],-r["ridge"],r["penalty"])

    pick={}
    for penalty in PENALTIES:
        opts=[key for key,value in data.items() if value["penalty"]==penalty]
        pick[str(penalty)]=min(opts,key=criteria)
    chosen={
        "direct":pick["1.0"],
        "joint-only":pick["0.0"],
        "joint-focused":min((key for p,key in pick.items() if float(p)<1.),key=criteria),
        "nuisance-heavy":pick["4.0"],
    }
    weights=work/"joint-loss-coefficients.npz"
    np.savez_compressed(weights,**{name:arrays[stamp] for name,stamp in chosen.items()})
    plan=work/"joint-loss-selection.json"
    write_json(plan,{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"parents":identity,
        "weights_sha256":digest(weights),"mean_variance_identity_error":error,"regularizer_scale":scale,
        "selection":chosen,"penalties":PENALTIES,"ridges":RIDGES,
        "training_and_validation_seconds":perf_counter()-started,"score_grid":data,
        "frozen_validation":signed_metrics((1-2*dgold)*score(dv,dk))})


def read_fixture(work,manifest,panel):
    file=work/"frozen"/f"{panel}.json"
    assert digest(file)==manifest["panel_sha256"][panel]
    rows=read(file)
    expected=manifest["panels"][panel]
    assert [row["id"] for row in rows]==expected["group_ids"]
    return rows


def test(work,output):
    manifest,info,identity=parents(work)
    plan=work/"joint-loss-selection.json"
    selected=read(plan)
    assert selected["protocol"]==PROTOCOL and selected["parents"]==identity
    assert selected["source_sha256"]==digest(Path(__file__))
    weights=work/"joint-loss-coefficients.npz"
    assert digest(weights)==selected["weights_sha256"]
    runs={}
    with np.load(weights,allow_pickle=False) as data:
        for cohort in PANELS:
            q,k,_=features(work,cohort,info,False)
            rows=read_fixture(work,manifest,cohort)
            assert len(rows)==len(q)
            gold=np.asarray([[v["gold"] for v in row["views"]] for row in rows])
            runs[cohort]={"ids":[r["id"] for r in rows],"families":[r["family"] for r in rows],
                          "scores":{name:((1-2*gold)*score(q,k,weight)).tolist()
                                    for name,weight in {"frozen":None,**{f:data[f] for f in data.files}}.items()}}
    file=work/"joint-loss-test.json"
    write_json(file,{"protocol":PROTOCOL,"selection_sha256":digest(plan),"test":runs})
    rng=np.random.default_rng(147899)
    scorecards={}
    for panel,population in runs.items():
        families=np.asarray(population["families"])
        cells={k:np.asarray(v) for k,v in population["scores"].items()}
        n=len(population["ids"])
        assert all(len(x)==n for x in cells.values())
        draws=rng.integers(n,size=(15000,n))
        names=np.unique(families)
        fdraws=rng.integers(len(names),size=(15000,len(names)))
        measured={k:signed_metrics(x) for k,x in cells.items()}
        improvements={}
        policy=cells["joint-focused"]
        for control in ("frozen","direct"):
            baseline=cells[control]
            outcomes={"complete":(policy>0).all(axis=1).astype(float)-(baseline>0).all(axis=1),
                      "positive_joint":(policy.mean(axis=1)>0).astype(float)-(baseline.mean(axis=1)>0)}
            estimates={}
            for key,delta in outcomes.items():
                family=np.asarray([delta[labels==families].mean() for labels in names])
                estimates[key]={"mean":float(delta.mean()),
                    "paired95":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                    "family_equal_weight":float(family.mean()),
                    "paired_family95":np.quantile(family[fdraws].mean(axis=1),[.025,.975]).tolist()}
            improvements[control]=estimates
        scorecards[panel]={"n":n,"families":len(names),"scores":measured,"joint_focused":improvements}
    def passed(result,name):
        for control in ("frozen","direct"):
            cell=result["joint_focused"][control][name]
            if cell["mean"]<.05 or min(cell["paired95"][0],cell["paired_family95"][0])<=0:
                return False
        return True
    gates={name:all(passed(scorecards[panel],name) for panel in PANELS[:2])
           for name in ("complete","positive_joint")}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":{p.stem:digest(p) for p in (plan,file)},
        "separate_input_sha256":identity,"panels":scorecards,"gate":gates,"chosen":selected["selection"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    train=sub.add_parser("fit")
    train.add_argument("work",type=Path)
    evaluate=sub.add_parser("test")
    evaluate.add_argument("work",type=Path)
    evaluate.add_argument("output",type=Path)
    a=parser.parse_args()
    if a.phase=="fit":
        fit(a.work)
    else:
        test(a.work,a.output)
