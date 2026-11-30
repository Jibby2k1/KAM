#!/usr/bin/env python3
"""Compare blind relocation effects at matched depth and replay a conservative guard."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read

BANDS = ((2048,4096),(4096,8128))
MODES = ("original-32","bm25-32","uniform-32")
BOOT = 10000
PROTOCOL = "kam-nq-layout-cohort-shift-v1"


def inputs(work, native):
    prefix = "nq-native-layout" if native else "nq-blind"
    manifest = work/f"{prefix}-manifest.json"
    spec = read(manifest)
    cases = [p["supported"] for p in spec["pairs"]] if native else spec["cases"]
    shards = spec["shards"]
    samples, retrieval = {}, []
    for seed in SEEDS:
        flow = {k:[] for k in MODES}
        retrieved = []
        for shard in range(shards):
            path=work/f"{prefix}-{seed}-{shard}.json"
            record=read(path)
            assert record["manifest_sha256"] == digest(manifest)
            for mode in MODES:
                key = "outcomes" if native else "records"
                rows = record[key][mode]
                flow[mode].extend(row for row in rows if not native or row["label"]=="supported")
            found = record["localization"] if native else {r["id"]:r for r in record["retrieval"]}
            retrieved.extend(found[row["id"]] for row in rows if not native or row["label"]=="supported")
        assert all([r["id"] for r in rows]==[r["id"] for r in cases] for rows in flow.values())
        if seed == SEEDS[0]:
            retrieval = retrieved
        else:
            assert retrieved == retrieval
        samples[seed] = flow
    by_mode = {mode:{key:np.array([[row[key] for row in samples[seed][mode]] for seed in SEEDS],dtype=float)
                     for key in ("f1","abstained")} for mode in MODES}
    return manifest, cases, by_mode, {mode:np.array([row[mode]["alias"] for row in retrieval])
                                      for mode in MODES[1:]}


def run(early, native):
    rng = np.random.default_rng(731969)
    studies, effects, simulations, locks = {}, {}, {}, {}
    for source, is_native in ((early,False),(native,True)):
        path,cases,arms,aliases = inputs(source,is_native)
        name = "matched_native" if is_native else "supported_only"
        locks[name] = digest(path)
        ids = np.array([r["title_sha256"] for r in cases])
        lengths = np.array([r["input_tokens"] for r in cases])
        shifts = {"original":arms["bm25-32"]["f1"]-arms["original-32"]["f1"],
                  "uniform":arms["bm25-32"]["f1"]-arms["uniform-32"]["f1"]}
        original, mover = (arms[mode] for mode in MODES[:2])
        protected = np.where(original["abstained"].astype(bool), original["f1"], mover["f1"])
        bands = {}
        for low,high in BANDS:
            mask = (lengths>low)&(lengths<=high)
            count = int(mask.sum())
            sample_ids = rng.integers(count,size=(BOOT,count))
            key = f"{low+1}-{high}"
            bands[key] = {"articles":count,"answer_string_hit":{k:float(np.mean(v[mask])) for k,v in aliases.items()},
                          **{k:article_ci(a[:,mask],ids[mask]) for k,a in shifts.items()}}
            for control,array in shifts.items():
                values = array[:,mask]
                simulations[name,key,control] = values[:,sample_ids].mean(axis=(0,2))
                effects[name,key,control] = float(values.mean())
        studies[name] = {"bands":bands,"protected_gain":article_ci(protected-original["f1"],ids),
            "raw_gain":article_ci(shifts["original"],ids),"median_tokens":float(np.median(lengths))}

    keys = tuple(studies["supported_only"]["bands"])
    standardized = {}
    for control in ("original","uniform"):
        early_effect, late_effect = (float(np.mean([effects[name,k,control] for k in keys]))
                                     for name in ("supported_only","matched_native"))
        paired_sims = np.mean([simulations["matched_native",k,control]-simulations["supported_only",k,control]
                               for k in keys],axis=0)
        standardized[control] = {"supported_only_50_50":early_effect,"matched_native_50_50":late_effect,
            "matched_native_minus_supported_only":late_effect-early_effect,
            "independent_articles_paired_checkpoints95":np.quantile(paired_sims,(.025,.975)).tolist()}
    return {"protocol":PROTOCOL,"manifest_locks":locks,"studies":studies,"equal_depth_mix":standardized}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("early","native","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    write_json(args.output,run(args.early,args.native))
