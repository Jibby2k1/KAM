#!/usr/bin/env python3
"""Separate strict accuracy, output ties and within-question evidence ranking."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_musique_oracle_answerability import LAYOUTS
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_musique_answerability import answerability
from summarize_kam_native_sufficiency_fit import OBJECTIVES, tie_diagnostics

PROTOCOL = "kam-native-sufficiency-readout-precision-v1"
READOUTS = ("bf16","float32","factored64")


def strict(x):
    return np.mean(x>0, axis=-1)


def tie_credit(x):
    return ((x>0) + .5*(x==0)).mean(axis=-1)


def rank(x):
    spread = x.sum(axis=-1)
    return (spread > 0).astype(float) + .5*(spread == 0)


def estimate(scores, families):
    table = {}
    for obj in OBJECTIVES:
        table[obj] = {precision: answerability(scores[obj, precision]) | tie_diagnostics(scores[obj, precision])
                      for precision in READOUTS}
        b, f = scores[obj, "bf16"], scores[obj, "factored64"]
        table[obj]["fp64_minus_bf16"] = {name: continuous_interval(metric(f)-metric(b), families)
                                        for name,metric in (("strict_accuracy",strict),("tie_credit",tie_credit),("rank",rank))}
    table["sufficiency_minus_control"] = {
        precision: {name: continuous_interval(metric(scores["sufficiency",precision])-metric(scores["control",precision]),
                                                families)
                    for name,metric in (("strict_accuracy",strict),("tie_credit",tie_credit),("rank",rank))}
        for precision in READOUTS}
    table["rank_vs_half"] = {obj: continuous_interval(rank(scores[obj,"factored64"])-.5,families) for obj in OBJECTIVES}
    return table


def summarize(work):
    fixtures = {"native": work/"native-sufficiency-broad"/"test"/"manifest.json",
                "exact": work/"musique-oracle-answerability"/"manifest.json"}
    loaded = {label: read(p) for label,p in fixtures.items()}
    ids = {label: [(r["id"]+"@"+c,r["family"],o) for r in s["cases"] for c in CLASSES for o in (0,1)]
           for label,s in loaded.items()}
    families = {label: np.asarray([r["family"] for r in s["cases"]]) for label,s in loaded.items()}
    views = {"native": ("4096","8192"), "exact": tuple(LAYOUTS)}
    hashes, records = {}, {}
    for obj in OBJECTIVES:
        records[obj] = []
        for seed in SEEDS:
            f = work/f"sufficiency-readout-{seed}-{obj}.json"
            prior = work/f"native-sufficiency-eval-{seed}-{obj}.json"
            run, frozen = map(read,(f,prior))
            assert (run["protocol"],run["seed"],run["objective"],run["adapter_sha256"]) == (
                PROTOCOL,seed,obj,frozen["adapter_sha256"])
            assert run["baseline_sha256"]==digest(prior)
            assert all(run[f"{label}_sha256"]==digest(p) for label,p in fixtures.items())
            records[obj].append(run["outcomes"])
            hashes[f.stem]=digest(f)

    summary = {}
    for policy in ("protected","flash"):
        summary[policy] = {}
        for label, dimensions in views.items():
            summary[policy][label] = {}
            for width in dimensions:
                nested = {}
                for obj in OBJECTIVES:
                    cells = [r[policy][label][width] for r in records[obj]]
                    for mode in READOUTS:
                        margins = []
                        for seed, cell in zip(SEEDS,cells,strict=True):
                            if label=="native" and mode=="bf16":
                                frozen=read(work/f"native-sufficiency-eval-{seed}-{obj}.json")
                                witnessed=[r["margin"] for r in frozen["outcomes"][width][policy]["answerability"]]
                                assert [r["margins"][mode] for r in cell]==witnessed
                            values = [row | {"margin": row["margins"][mode]} for row in cell]
                            aligned = margin_panel(values,ids[label],exact=True)
                            margins.append(aligned.reshape(len(families[label]),2))
                        nested[obj,mode] = np.stack(margins)
                summary[policy][label][width] = estimate(nested,families[label])

    strict_gain = summary["protected"]["native"]["8192"]["sufficiency"]["fp64_minus_bf16"]["strict_accuracy"]
    rank_gain = summary["protected"]["native"]["8192"]["sufficiency_minus_control"]["factored64"]["rank"]
    delete_rank = summary["protected"]["exact"]["late"]["rank_vs_half"]["sufficiency"]
    return {"protocol":PROTOCOL,"outcomes":summary,"raw_sha256":hashes,
            "strict_recovery":strict_gain["mean_delta"]>=.05 and strict_gain["paired_family_bootstrap95_given_seeds"][0]>0,
            "native_fp64_rank_effect_positive":rank_gain["paired_family_bootstrap95_given_seeds"][0]>0,
            "exact_late_rank_pass":delete_rank["mean_delta"]>=.10 and delete_rank["paired_family_bootstrap95_given_seeds"][0]>0
                                and sum(x>0 for x in delete_rank["by_seed"])>=2}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    write_json(a.output,summarize(a.work))
