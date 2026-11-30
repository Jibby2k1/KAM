#!/usr/bin/env python3
"""Compare independent-paper and repeated-checkpoint budgets on fixed development data."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from analyze_kam_qasper_training_span import load_panel, span_basis
from audit_kam_natural_data import digest
from diagnose_kam_qasper_projection_width import projection_fit
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read


PROTOCOL = "kam-qasper-development-presentation-allocation-v1"
BUDGETS = (24,48)
REPEATS = 40
ARMS = ("repeated_checkpoint", "unique_paper")


def panel_metrics(train, validation, norms):
    basis, _ = span_basis(train)
    held = validation @ basis.T
    param, residual = projection_fit(train @ basis.T)
    score = held @ param
    return {"direction":(score>0)+.5*(score==0),"span_energy":np.sum(held**2,axis=-1)/norms}, residual


def training_cosines(train):
    # Both arms compare different checkpoints. Only the paper identity changes.
    normalized = train / np.linalg.norm(train,axis=-1,keepdims=True)
    cross_seed = np.stack([normalized[i] @ normalized[j].T for i,j in combinations(range(len(train)),2)])
    same = np.diagonal(cross_seed,axis1=-2,axis2=-1).flatten()
    different = cross_seed[:,~np.eye(train.shape[1],dtype=bool)].flatten()
    return {key:{"median":float(np.median(values)),"p10_p90":np.quantile(values,(.1,.9)).tolist()}
            for key,values in (("same_paper",same),("different_paper",different))}


def compare(captures, lock, manifest):
    assert read(lock)["qasper_manifest_sha256"] == digest(manifest)
    train, val, _, receipts = load_panel(captures,lock)
    info = read(manifest)["cases"]
    papers = np.array([r["title_sha256"] for r in info["calibration"] if "views_sha256" in r])
    shape = train.shape
    seeds = len(SEEDS)
    assert shape[:2] == (seeds,62) and val.shape[:2] == (seeds,len(papers))
    assert len(papers) == len(set(papers)) == 16
    norm = np.sum(val**2,axis=-1)
    assert np.all(norm > 0)
    rng = np.random.default_rng(731977)
    draws = [rng.permutation(shape[1]) for _ in range(REPEATS)]
    plan, results = {}, {}
    for budget in BUDGETS:
        arms = {key:[] for key in ARMS}
        residuals = []
        for index, order in enumerate(draws):
            repeated = train[:,order[:budget//seeds],:].reshape(budget,shape[-1])
            unique = train[(np.arange(budget)+index)%seeds,order[:budget]]
            for name, packet in zip(ARMS,(repeated,unique),strict=True):
                metrics, residual = panel_metrics(packet,val,norm)
                arms[name].append(metrics)
                residuals.append(residual)
        metrics = tuple(arms[ARMS[0]][0])
        arrays = {arm:{k:np.stack([r[k] for r in presets]) for k in metrics} for arm,presets in arms.items()}
        results[budget] = {arm:{k:article_ci(xs.mean(axis=0),papers) for k,xs in p.items()} for arm,p in arrays.items()}
        results[budget]["unique_minus_repeated"] = {}
        for k in metrics:
            delta = arrays["unique_paper"][k] - arrays["repeated_checkpoint"][k]
            results[budget]["unique_minus_repeated"][k] = article_ci(delta.mean(axis=0),papers) | {
                "positive_replays":int((delta.mean(axis=(1,2)) > 0).sum()),
                "gain_by_seed":delta.mean(axis=(0,2)).tolist()}
        results[budget]["max_gradient_residual"] = max(residuals)
        plan[budget] = {"repeated_papers":budget//seeds,"unique_papers":budget,"presentations":budget}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"probe_lock_sha256":digest(lock),
        "capture_sha256":receipts,"replays":REPEATS,"development_articles":len(papers),"plan":plan,"results":results,
        "training_cross_checkpoint_cosine":training_cosines(train)}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("captures","lock","manifest","output"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    write_json(args.output,compare(args.captures,args.lock,args.manifest))
