#!/usr/bin/env python3
"""Verify the locked binding readout receipts and report paired quartet results."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_one_pass_binding_readout import (
    ARMS, PROTOCOL, TEST, fixture, read, test_metrics,
)


def interval(delta, rng):
    draws = rng.integers(len(delta),size=(10000,len(delta)))
    return np.quantile(delta[draws].mean(axis=1),(.025,.975)).tolist()


def summarize(work, binding):
    manifest = binding/"frozen"/"binding-manifest.json"
    spec = read(manifest)
    lock_path = work/"readout-lock.json"
    lock = read(lock_path)
    assert lock["protocol"] == PROTOCOL and lock["binding_manifest_sha256"] == digest(manifest)
    references = ("vocabulary", "constant", "two-pass")
    report, raw, sources = {}, {}, set()
    for panel in TEST:
        rows = fixture(binding,spec,panel)
        path = work/f"readout-{panel}.json"
        outcome = read(path)
        assert (outcome["panel"],outcome["protocol"],outcome["groups"],outcome["model"]) == (
            panel,PROTOCOL,len(rows),lock["model"])
        assert outcome["selection_sha256"] == digest(lock_path)
        assert outcome["binding_manifest_sha256"] == digest(manifest)
        assert len(rows)==512 and set(outcome["scores"]) == set(references+ARMS)
        sources.add(outcome["source_sha256"])
        raw[path.stem] = digest(path)
        values = {key:np.asarray(matrix,dtype=np.float64) for key,matrix in outcome["scores"].items()}
        for matrix in values.values():
            assert matrix.shape == (len(rows)*4,2) and np.all(np.isfinite(matrix))
        data = {key:test_metrics(matrix) for key,matrix in values.items()}
        wins = {key:(matrix>0).reshape(-1,4,2) for key,matrix in values.items()}
        strict = {key:flag.all(axis=(1,2)).astype(float) for key,flag in wins.items()}
        single = {key:flag.mean(axis=(1,2)) for key,flag in wins.items()}
        grammar = np.array([r["family"] for r in rows])
        comparisons = {}
        for key in ARMS:
            difference = strict[key]-strict["constant"]
            transfer = single[key]-single["two-pass"]
            families = np.array([difference[grammar==label].mean() for label in np.unique(grammar)])
            bounds = interval(difference,np.random.default_rng(733211))
            comparisons[key] = {"strict_minus_constant":float(difference.mean()),
                "strict_ci95_articles":bounds,
                "strict_ci95_grammar_sensitivity":interval(families,np.random.default_rng(733213)),
                "single_view_minus_two_pass":float(transfer.mean()),
                "single_view_ci95_articles":interval(transfer,np.random.default_rng(733217)),
                "strict_gate":float(difference.mean())>=.10 and bounds[0]>0,
                "single_view_gate":float(transfer.mean())>=-.05}
        latency = {k:np.quantile(v,(.5,.95)).tolist() for k,v in outcome["latency_16_requests_ms"].items()}
        report[panel] = {"n":len(rows),"metrics":data,"comparisons":comparisons,
                         "warm_model_call_latency_p50_p95_ms":latency}
    assert len(sources)==1
    gates = [r["comparisons"]["center-penalty"] for r in report.values()]
    weights = {key:{k:v for k,v in row.items() if k not in ("weight","bias")}
               for key,row in lock["selected"].items()}
    selection = {"validation_grid":lock["grid"],"selected":weights,"validation_global_offset":lock["global_offset"],
                 "features_train_sha256":lock["fit_features_sha256"],
                 "features_validation_sha256":lock["val_features_sha256"]}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"locked_weight_receipt_sha256":digest(lock_path),
            "score_source_sha256":sources.pop(),"raw_sha256":raw,"selection":selection,"panels":report,
            "both_corpora_gate":all(r["strict_gate"] and r["single_view_gate"] for r in gates)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("binding",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    write_json(a.output,summarize(a.run,a.binding))
