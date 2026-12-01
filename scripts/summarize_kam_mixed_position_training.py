#!/usr/bin/env python3
"""Compare each fresh positional refit against its same-exposure frozen reference."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_position_training import ARMS,MODES,PANEL,PROTOCOL,SEEDS,TASKS,WIDTHS,file_hash
from prepare_kam_qasper_sufficiency import read


def summarize(work, output):
    manifest = work/"manifest.json"
    plan = read(manifest)
    assert plan["protocol"]==PROTOCOL
    records,hashes = {},{}
    for arm in ARMS:
        for mode in MODES:
            for seed in SEEDS:
                name = f"{arm}-{mode}-{seed}"
                path = work/name/"outcome.json"
                item = read(path)
                assert item["manifest_sha256"]==file_hash(manifest) and item["mode"]==mode
                assert item["train_sample_sha256"]==plan["references"][f"{arm}-{seed}"]["train_sample_sha256"]
                assert item["arm"]==arm and item["seed"]==seed
                records[arm,mode,seed] = item
                hashes[f"ld-posfit-{name}"] = file_hash(path)
    assert len({row["gpu"] for row in records.values()})==1
    rng = np.random.default_rng(660581)
    boot = rng.integers(PANEL,size=(10000,PANEL))
    methods={}
    for arm in ARMS:
        reference = [records[arm,"native-reference",seed] for seed in SEEDS]
        methods[arm]={}
        for mode in MODES:
            chosen = [records[arm,mode,seed] for seed in SEEDS]
            figures={}
            for width in WIDTHS:
                test = str(width)
                figures[test]={}
                for skill in TASKS:
                    a,b = ([r["test"][test][skill] for r in ch] for ch in (chosen,reference))
                    areas = {}
                    metric=("loss","right","oracle_kl_by_episode") if skill=="transition" else ("loss","right")
                    for m in metric:
                        p,q = (np.asarray([v[m] for v in r],dtype=float) for r in (a,b))
                        assert p.shape==q.shape==(len(SEEDS),PANEL)
                        diff = p-q
                        areas[m]={"mean":float(p.mean()),"reference_mean":float(q.mean()),
                                  "paired_delta":float(diff.mean()),
                                  "ci95":np.quantile(diff.mean(0)[boot].mean(1),[.025,.975]).tolist(),
                                  "difference_by_seed":diff.mean(1).tolist()}
                    figures[test][skill]=areas
            p,g = (figures[w]["delayed-copy"]["right"] for w in ("80","48"))
            ok = p["paired_delta"]>=.20 and p["ci95"][0]>0. and g["ci95"][0]>=-.02
            methods[arm][mode]={"test":figures,"primary_passed":bool(ok),
                                "train_seconds":[p["train_seconds"] for p in chosen],
                                "peak_total_bytes":[p["peak_total_bytes"] for p in chosen],
                                "translation_logit_errors":[p["profile"].get("largest_logit_error_under_translation") for p in chosen]}
    write_json(output,{"protocol":"kam-ld04-mixed-position-training-summary-v1","manifest_sha256":file_hash(manifest),
                       "raw_sha256":hashes,"results":methods,"paired_seeds":SEEDS,
                       "conditions":"same fit token order and independent per-width test episodes",
                       "bootstrap_scope":"paired episode resampling conditional on measured seeds"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    summarize(a.work,a.output)
