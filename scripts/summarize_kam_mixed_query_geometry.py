#!/usr/bin/env python3
"""Score the predeclared Q/K factorial and frozen interventions."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_query_geometry import BOOTSTRAP_THRESHOLD, KERNELS, MAPS, PANEL, PROTOCOL, SEEDS, STEP_BATCH, STEPS, TASKS, WIDTHS, file_hash
from prepare_kam_qasper_sufficiency import read

REFERENCE = "dense-reference"


def summarize(work, output):
    manifest = work/"manifest.json"
    p = read(manifest)
    sig = file_hash(manifest)
    assert p["protocol"] == PROTOCOL
    cells, hashes, gpus = {}, {}, set()
    for seed in SEEDS:
        train = None
        for k in (*KERNELS,REFERENCE):
            file = work/f"ld-qk-{seed}-{k}.json"
            r = read(file)
            assert r["protocol"] == PROTOCOL and r["manifest_sha256"] == sig and r["seed"] == seed and r["kernel"] == k
            assert r["steps"] == STEPS and r["labels"] == STEPS*STEP_BATCH
            assert len(r["runs"]) == (1 if k==REFERENCE else len(MAPS))
            assert r["train_data_sha256"] == train or train is None
            train = r["train_data_sha256"]
            cells.update({(seed,row["case"]): row for row in r["runs"]})
            hashes[file.stem] = file_hash(file)
            gpus.add(r["gpu"])
    assert len(gpus) == 1
    names = sorted({name for _,name in cells})
    draw = np.random.default_rng(761519).integers(PANEL,size=(10000,PANEL))

    def contrast(a,b,w,t,key):
        left,right = (np.asarray([cells[s,v]["native"][str(w)][t][key] for s in SEEDS],dtype=float) for v in (a,b))
        assert left.shape == right.shape == (len(SEEDS),PANEL)
        difference = left-right
        return {"delta": float(difference.mean()), "per_seed": difference.mean(1).tolist(),
                "interval": np.quantile(difference.mean(0)[draw].mean(1),[.025,.975]).tolist()}

    primary = contrast("silu-silu-dot-unit","affine-affine-dot-unit",48,"association","right")
    gate = (primary["delta"] >= BOOTSTRAP_THRESHOLD and primary["interval"][0] > 0
            and sum(x > 0 for x in primary["per_seed"]) >= 2)
    references = {}
    lifts = {}
    for k in KERNELS:
        anc = "affine-affine-"+k
        lifts[k] = {
            f"{a}-{b}": {str(w): {t: contrast(f"{a}-{b}-{k}",anc,w,t,"right") for t in TASKS} for w in WIDTHS}
            for a,b in MAPS if (a,b) != ("affine","affine")
        }
    for name in names:
        references[name] = {str(w): {t: {
            "accuracy": float(np.mean([cells[s,name]["native"][str(w)][t]["accuracy"] for s in SEEDS])),
            "nll": float(np.mean([cells[s,name]["native"][str(w)][t]["nll"] for s in SEEDS])),
            "versus_dense_accuracy": contrast(name,REFERENCE,w,t,"right"),
        } for t in TASKS} for w in WIDTHS}
    replays = {}
    for name in names:
        if name == REFERENCE:
            continue
        samples = [cells[s,name] for s in SEEDS]
        variance = {}
        for tag in ("initial_jacobians","final_jacobians"):
            variance[tag] = {qmode: {metric: float(np.mean([
                layer[qmode][metric] for row in samples for layer in row[tag]
            ])) for metric in ("mean_spectral_norm","mean_effective_rank","mean_frobenius_norm",
                               "mapped_vector_norm_mean","mapped_vector_norm_std")} for qmode in ("query","key")}
        replays[name] = {
            "jacobian": variance,
            "tangent_minus_native_association_nll": [r["tangent_replay"]["48"]["association"]["nll"]
                                                     - r["native"]["48"]["association"]["nll"] for r in samples],
            "temperature_minus_native_association_nll": {
                str(scale): [r["temperature_replay"][str(scale)]["48"]["association"]["nll"]
                             -r["native"]["48"]["association"]["nll"] for r in samples]
                for scale in p["frozen_temperature_perturbations"]
            },
        }
    write_json(output, {
        "protocol": "kam-ld05-mixed-query-geometry-summary-v1", "manifest_sha256": sig, "raw_sha256": hashes,
        "gpu": next(iter(gpus)), "primary": primary, "primary_passed": bool(gate),
        "maps_vs_matched_affine": lifts, "heldout": references, "replay_and_derivatives": replays,
        "training": {name: [{"seconds": cells[s,name]["train_seconds"],
                             "peak_bytes": cells[s,name]["training_peak_gpu_bytes"],
                             "params": cells[s,name]["parameter_count"]} for s in SEEDS] for name in names},
        "paired_uncertainty": "episode bootstrap conditional on three seed pairs; nonprimary contrasts are exploratory",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    summarize(a.work,a.output)
