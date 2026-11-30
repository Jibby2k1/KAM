#!/usr/bin/env python3
"""Compare fixed nonlinear kernels for paired evidence scores on archived full states."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from diagnose_kam_qasper_projection_width import PROTOCOL as CAPTURE_PROTOCOL, projection_fit
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read

PROTOCOL = "kam-qasper-kernel-sufficiency-development-v1"
ARMS = ("affine", "radial", "quadratic")
DIMENSIONS = 4096
FIT_VIEWS = ("removed", "sham")
ARRAYS = ("train_intact", *(f"{phase}_{view}" for phase in ("train","calibration") for view in FIT_VIEWS))


def load_arrays(captures, manifest, weights):
    captures_by_seed, pin = [], {}
    frozen = read(weights)
    for seed in SEEDS:
        note = captures/f"projection-hidden-{seed}.json"
        data = note.with_suffix(".npz")
        receipt = read(note)
        assert (receipt["protocol"], receipt["seed"], receipt["manifest_sha256"]) == (
            CAPTURE_PROTOCOL,seed,digest(manifest))
        assert receipt["captures_sha256"]==digest(data) and receipt["adapter_sha256"]==frozen["checkpoint_sha256"][str(seed)]
        with np.load(data,allow_pickle=False) as packet:
            captures_by_seed.append({k:packet[k] for k in ARRAYS})
        pin[note.stem]={"receipt_sha256":digest(note),"feature_sha256":digest(data)}
    return {k:np.stack([row[k] for row in captures_by_seed]).astype(np.float64) for k in ARRAYS},pin


def dist2(a,b,dot):
    return np.maximum(0.,np.einsum("ij,ij->i",a,a)[:,None]+np.einsum("ij,ij->i",b,b)[None,:]-2*dot)


def kernel(arm,a,b,radius2,quadratic_scale):
    product=a @ b.T
    if arm=="affine":
        return product
    if arm=="radial":
        return np.exp(-dist2(a,b,product)/(2*radius2))
    assert arm=="quadratic"
    return product + product**2/quadratic_scale


def pair_matrix(op, removed, sham, fit_removed, fit_sham):
    return (op(removed,fit_removed)-op(removed,fit_sham)
            -op(sham,fit_removed)+op(sham,fit_sham))


def agreement(score):
    return (score>0).astype(float)+.5*(score==0)


def fit(captures, manifest, full_width, report, export=None):
    panel=read(manifest)
    ordinary=read(full_width)
    assert ordinary["qasper_manifest_sha256"]==digest(manifest) and ordinary["width"]==DIMENSIONS
    data,pins=load_arrays(captures,manifest,full_width)
    point=data["train_intact"].reshape(-1,DIMENSIONS)
    center=point.mean(axis=0)
    norm=np.sqrt(32/DIMENSIONS)/np.maximum(point.std(axis=0),.1)
    train=(point-center)*norm
    pairwise=dist2(train,train,train@train.T)
    radius2=float(np.median(pairwise[np.triu_indices(len(train),1)]))
    quadratic_scale=float(np.mean(np.einsum("ij,ij->i",train,train)))
    assert radius2>0 and quadratic_scale>0
    known={k:((x-center)*norm).reshape(-1,DIMENSIONS) for k,x in data.items() if k!="train_intact"}
    fit_removed,fit_sham=(known[f"train_{view}"] for view in FIT_VIEWS)
    cal_removed,cal_sham=(known[f"calibration_{view}"] for view in FIT_VIEWS)
    qids=np.array([r["title_sha256"] for r in panel["cases"]["calibration"] if "views_sha256" in r])
    calibration_shape=(len(SEEDS),len(qids))
    assert cal_removed.shape[0]==len(SEEDS)*len(qids) and len(qids)==16
    assert np.isfinite(fit_removed).all() and np.isfinite(fit_sham).all()
    target_trace=float(np.sum((fit_removed-fit_sham)**2))
    judgments,coefs,descriptions={}, {}, {}
    affine_margins = None
    for arm in ARMS:
        def op(a,b):
            return kernel(arm,a,b,radius2,quadratic_scale)

        gram=pair_matrix(op,fit_removed,fit_sham,fit_removed,fit_sham)
        sym=(gram+gram.T)/2
        amplitude=target_trace/np.trace(sym)
        sym*=amplitude
        eig,v=np.linalg.eigh(sym)
        tolerance=eig[-1]*1e-11
        assert eig[0]>-tolerance
        positive=eig>tolerance
        directions=v[:,positive]
        scale=np.sqrt(eig[positive])
        x=directions*scale
        weights,residual=projection_fit(x)
        dual=directions @ (weights/scale)
        cal=amplitude*pair_matrix(op,cal_removed,cal_sham,fit_removed,fit_sham)
        score=cal @ dual
        train_score=x @ weights
        accuracy=agreement(score.reshape(calibration_shape))
        judgments[arm]=accuracy
        coefs[arm]=dual
        descriptions[arm]={"kernel_multiplier":float(amplitude),"active_rank":int(positive.sum()),
            "signed_feature_trace":float(np.trace(sym)),"fit_gradient_norm":residual,
            "train_direction":float(np.mean(agreement(train_score))),"calibration_direction":article_ci(accuracy,qids),
            "relative_calibration_margin":float(np.median(score))}
        if arm=="affine":
            ref=(data["calibration_removed"]-data["calibration_sham"])@np.asarray(ordinary["weights"])
            assert np.array_equal(np.sign(score.reshape(calibration_shape)),np.sign(ref))
            affine_margins = score
            descriptions[arm]["heldout_margin_max_difference_vs_frozen_fp32"]=float(
                np.max(np.abs(score.reshape(calibration_shape)-ref)))
        else:
            assert affine_margins is not None
            factor = float(score @ affine_margins / (affine_margins @ affine_margins))
            residuals = np.abs(score-factor*affine_margins)
            descriptions[arm]["margin_geometry"] = {
                "correlation_with_affine":float(np.corrcoef(affine_margins,score)[0,1]),
                "least_squares_affine_rescaling":factor,
                "median_absolute_residual":float(np.median(residuals)),
                "residual_below_rescaled_margin_count":int((residuals<factor*np.abs(affine_margins)).sum())}
    eligible=[]
    diffs={}
    for arm in ARMS[1:]:
        change=judgments[arm]-judgments["affine"]
        measured=article_ci(change,qids)
        by_seed=change.mean(axis=1).tolist()
        diffs[arm]=measured | {"seed_gains":by_seed}
        if measured["article_mean"]>=.05 and measured["article_bootstrap95_given_seeds"][0]>0 and sum(d>0 for d in by_seed)>=2:
            eligible.append(arm)
    selected=max(eligible,key=lambda variant:diffs[variant]["article_mean"]) if eligible else None
    if selected and export is not None:
        array=export.with_suffix(".npz")
        np.savez_compressed(array,fit_removed=fit_removed,fit_sham=fit_sham,norm=norm,center=center,dual=coefs[selected])
        write_json(export,{"protocol":PROTOCOL,"locked_at":datetime.now().astimezone().isoformat(timespec="seconds"),
            "dictionary_sha256":digest(array),"manifest_sha256":digest(manifest),"width":DIMENSIONS,
            "frozen_full_width_sha256":digest(full_width),"checkpoint_sha256":ordinary["checkpoint_sha256"],
            "arm":selected,"radius2":radius2,"quadratic_scale":quadratic_scale,
            "amplitude":descriptions[selected]["kernel_multiplier"]})
    write_json(report,{"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"full_width_sha256":digest(full_width),
        "capture_locks":pins,"training_pair_presentations":len(fit_removed),"fit_coefficients":len(fit_removed),
        "calibration_papers":len(qids),"radius2":radius2,"quadratic_scale":quadratic_scale,"arms":descriptions,
        "changes_from_affine":diffs,"selected_for_frozen_test":selected})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("captures","manifest","full_width","summary"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--export",type=Path)
    args=cli.parse_args()
    fit(args.captures,args.manifest,args.full_width,args.summary,args.export)
