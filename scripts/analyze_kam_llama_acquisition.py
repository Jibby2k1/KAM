#!/usr/bin/env python3
"""Measure sustained across-domain acquisition with matched archived adapter curves."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

DOMAINS = ("wiki", "code", "math")
ARMS = ("kam", "dot")
ABSOLUTE = (.02, .05, .10)
FRACTIONS = (.25, .50, .75)


def sustained(curve, threshold, ages):
    candidate = [int(age) for i,age in enumerate(ages[:-2]) if np.all(curve[i:i+3] >= threshold)]
    return candidate[0] if candidate else None


def analyze(archive, verified, output):
    recorded = read(verified)
    raw = json.loads(gzip.decompress(archive.read_bytes()))
    assert set(raw) == set(recorded["raw_sha256"])
    assert all(sha256(text.encode()).hexdigest()==recorded["raw_sha256"][name] for name,text in raw.items())
    inputs = {k:json.loads(v) for k,v in raw.items()}
    manifest = inputs.pop("llama-trajectory-manifest")
    ages = np.array(manifest["ages"])
    assert list(ages) == recorded["ages"] and ages[0] == 0
    indexed = {(row["seed"],row["arm"]):row for row in inputs.values()}
    seeds = sorted({seed for seed,_ in indexed})
    assert len(seeds) == 3 and len(indexed) == 6
    gpu = {row["gpu"] for row in indexed.values()}
    assert len(gpu) == 1
    exposure = {row["fit"]["train_tokens"] for row in indexed.values()}
    assert len(exposure) == 1 and next(iter(exposure)) % int(ages[-1]) == 0
    elapsed = {arm:[indexed[seed,arm]["fit"]["training"][-1]["elapsed_s"] for seed in seeds] for arm in ARMS}
    results = {}
    for domain in DOMAINS:
        losses = np.asarray([[[indexed[seed,arm]["probes"][str(age)]["validation"][domain]["nll"]
                               for age in ages] for seed in seeds] for arm in ARMS])
        windows = len(manifest["test_geometries"]["validation"][domain]["positions"])
        assert losses.shape == (len(ARMS),len(seeds),len(ages),windows)
        np.testing.assert_allclose(losses[0,:,0],losses[1,:,0],rtol=0.,atol=1e-6)
        gains = losses[:, :, :1] - losses
        summaries = gains.mean(-1)
        diffs = gains[1]-gains[0]
        progress = {}
        area = {}
        rng = np.random.default_rng(462192)
        window_indices = rng.integers(windows,size=(10000,windows))
        for axis,values in (("updates",ages.astype(float)),("log_updates",np.log1p(ages))):
            per_window = np.sum((diffs[:,1:]+diffs[:,:-1])*.5*np.diff(values)[None,:,None],axis=1)/values[-1]
            draws = per_window[:,window_indices].mean(axis=(0,2))
            area[axis] = {"dot_minus_kam_gain":float(per_window.mean()),
                          "ci95":np.quantile(draws,[.025,.975]).tolist(),
                          "per_seed":per_window.mean(1).tolist()}
        for name,thresholds in (("absolute_nats",{str(x):[x]*len(seeds) for x in ABSOLUTE}),
                                ("fraction_of_paired_dot_endpoint",
                                 {str(x):[float(x*z) for z in summaries[1,:,-1]] for x in FRACTIONS})):
            assert all(threshold>0 for combine in thresholds.values() for threshold in combine)
            progress[name] = {}
            for label,limits in thresholds.items():
                crossings = {arm:[sustained(summaries[k,j],limits[j],ages) for j in range(len(seeds))]
                             for k,arm in enumerate(ARMS)}
                labels = []
                for kam,dot in zip(*crossings.values(),strict=True):
                    if kam is None and dot is None:
                        labels.append("both_censored")
                    elif kam is None or (dot is not None and dot<kam):
                        labels.append("dot_first")
                    elif dot is None or kam<dot:
                        labels.append("kam_first")
                    else:
                        labels.append("same_checkpoint")
                progress[name][label] = {"target_nats":limits,"crossings":crossings,"paired_order":labels}
        results[domain] = {"sustained":progress,"area":area,
                           "mean_gain_by_arm":{arm:summaries[k].mean(0).tolist() for k,arm in enumerate(ARMS)}}
    directions = {}
    for family,chosen in (("absolute_nats","0.05"),("fraction_of_paired_dot_endpoint","0.5")):
        directions[family] = {}
        for arm in ARMS:
            by_seed = []
            for i in range(len(seeds)):
                panel = {domain:results[domain]["sustained"][family][chosen]["crossings"][arm][i]
                         for domain in DOMAINS}
                by_seed.append(panel)
            directions[family][arm] = by_seed
    write_json(output, {"protocol":"kam-ld01-archived-llama-acquisition-v1","archive_sha256":digest(archive),
                        "parent_summary_sha256":digest(verified),"raw_sha256":recorded["raw_sha256"],
                        "source_sha256":digest(Path(__file__)),"ages":ages.tolist(),"seeds":seeds,
                        "fit_gpu":next(iter(gpu)),"targets_per_update":next(iter(exposure))//int(ages[-1]),
                        "reported_training_seconds":elapsed,
                        "censoring":"first checkpoint of three consecutive threshold passes; later starts cannot be observed",
                        "coverage":"same 12 fixed validation windows per domain at all checkpoints",
                        "independent_seed_uncertainty":"separate per-seed outcomes; bootstrap resamples windows only",
                        "results":results,"order_examples":directions})


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","verified","output"):
        a.add_argument(name,type=Path)
    args = a.parse_args()
    analyze(args.archive,args.verified,args.output)
