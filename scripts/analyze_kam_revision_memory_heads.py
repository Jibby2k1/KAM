#!/usr/bin/env python3
"""Turn paired calibration results into an independent transfer sizing receipt."""

import argparse
from math import ceil, sqrt
from pathlib import Path

import numpy as np

from analyze_kam_revision_reader_development import REPLICATES, block_draw
from audit_kam_natural_data import digest
from fit_kam_revision_memory_heads import ARMS, PROTOCOL, SEEDS, VIEWS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

OUT_PROTOCOL = "kam-ld12-revision-memory-calibration-v1"
MIN_EFFECT = .05


def wilson_upper(k, n):
    point = k/n
    z = 1.6448536269514722
    adjusted = point+z*z/(2*n)
    error = z*sqrt((point*(1-point)+z*z/(4*n))/n)
    return (adjusted+error)/(1+z*z/n)


def summarize(work, split, output):
    manifest = split/"revision-update-training-manifest.json"
    doc = read(manifest)
    cases = read(split/"calibration-inputs.json")
    assert doc["partitions"]["calibration"]["inputs_sha256"] == digest(split/"calibration-inputs.json")
    rows = {}
    sources = {}
    for seed in SEEDS:
        p = work/f"revision-memory-{seed}.json"
        r = read(p)
        assert r["protocol"]==PROTOCOL and r["seed"]==seed and r["calibration_only"]
        assert r["split_manifest_sha256"]==digest(manifest) and r["future_mask_and_radial_control_passed"]
        for arm, row in r["arms"].items():
            assert digest(work/f"{arm}-{seed}.pt")==row["checkpoint_sha256"]
        sources[p.stem]=digest(p)
        rows[seed]=r
    assert len({r["frozen_features_sha256"] for r in rows.values()})==1
    assert len({a["parameters"] for r in rows.values() for a in r["arms"].values()})==1
    idx = [c["id"] for c in cases]
    patterns = [(cid,v) for cid in idx for v in VIEWS]
    flags, metrics = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            assert list(map(lambda i:(i["id"],i["view"]),rows[seed]["arms"][arm]["rows"]))==patterns
        flags[arm] = np.asarray([[d["correct"] for d in rows[seed]["arms"][arm]["rows"]]
                                 for seed in SEEDS],dtype=bool).reshape(len(SEEDS),len(idx),len(VIEWS))
        performance = flags[arm]
        per_seed = {str(s):{k:rows[s]["arms"][arm][k]
                           for k in ("accuracy","nll","joint_before_after","view_accuracy","training_seconds")}
                    for s in SEEDS}
        metrics[arm]={"seed_outcomes":per_seed,"mean_nll":float(np.mean([v["nll"] for v in per_seed.values()])),
                      "joint_before_after":float(performance[:,:,:2].all(axis=-1).mean()),
                      "view_success":dict(zip(VIEWS,performance.mean(axis=(0,1)).tolist(),strict=True))}
    dot, radial = (flags[a] for a in ARMS)
    difference = {
        "paired_before_after":radial[:,:,:2].all(-1).astype(float)-dot[:,:,:2].all(-1),
        "all_three":radial[:,:,:3].all(-1).astype(float)-dot[:,:,:3].all(-1),
        "sham_success":radial[:,:,2].astype(float)-dot[:,:,2],
        "unknown_abstention":radial[:,:,3].astype(float)-dot[:,:,3],
    }
    rng = np.random.default_rng(931521)
    cw, countries = block_draw([c["country"] for c in cases],rng)
    mw, months = block_draw([c["observation"] for c in cases],rng)
    weights = {"country":cw,"month":mw,"country_month":cw*mw}
    paired = {}
    for key,cells in difference.items():
        values = cells.mean(axis=0)
        intervals = {}
        for group, reweights in weights.items():
            keep = reweights.sum(axis=1)>0
            w = reweights[keep]
            boot = (w@values)/w.sum(axis=1)
            intervals[group] = np.quantile(boot,[.025,.975]).tolist()
        paired[key]={"difference_mean":float(values.mean()), "intervals":intervals,
                     "per_seed":cells.mean(axis=1).tolist()}
    discordant = int(np.any(difference["paired_before_after"]!=0,axis=0).sum())
    variance_ceiling = wilson_upper(discordant,len(cases))
    independent_addresses = ceil(7.848879*variance_ceiling/MIN_EFFECT**2)
    write_json(output,{
        "protocol":OUT_PROTOCOL,"script_sha256":digest(Path(__file__)),"calibration_manifest_sha256":digest(manifest),
        "raw_sha256":sources,"fit_seeds":SEEDS,"cases":len(cases),"country_blocks":countries,
        "observation_month_blocks":months,"bootstrap_replicates":REPLICATES,"metrics":metrics,"paired":paired,
        "planning":{"effect_goal":MIN_EFFECT,"addresses_with_per_seed_disagreement":discordant,
                    "one_sided_iid_discordance_upper":variance_ceiling,
                    "unclustered_addresses_from_upper_discordance":independent_addresses,
                    "notes":"independent-address planning only; blocks, cohort shift and fixed seeds are separate sensitivities"},
        "conditional_on_measured_fit_seeds":True,"independent_transfer_opened":False})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work","split","output"):
        ap.add_argument(name,type=Path)
    a = ap.parse_args()
    summarize(a.work,a.split,a.output)
