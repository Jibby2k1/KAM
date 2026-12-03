"""Reduce matched residual-patch and representation geometry tapes on HPG."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import math
import os

import numpy as np

from native_metrics import HELD, SEEDS, digest, owner_read, sign_margins, summarize_panel, write_fresh

PROTOCOL = "kam-wikisql-strict-short-residual-patch-v1"
LAYERS = (8, 16, 24)
ARMS = ("cell", "cell_control", "background", "answer", "answer_control")
CONTRASTS = {
    "cell_over_control": ("cell", "cell_control"),
    "answer_over_control": ("answer", "answer_control"),
    "cell_over_background": ("cell", "background"),
    "cell_over_protected": ("cell", "protected"),
    "answer_over_protected": ("answer", "protected"),
}


def compact_summary(panel, draws):
    summary = summarize_panel(panel, draws)
    return {"follow": summary["follow_mean"], "follow_count": summary["follow_count"],
            "follow_95_interval": summary["follow_95_interval"],
            "follow_count_by_seed": summary["follow_count_by_seed"],
            "all_six": summary["all_six_accuracy"], "all_six_count": summary["all_six_count"],
            "sham_given_factual_correct": summary["sham_given_factual_correct"],
            "sham_factual_correct_count": summary["sham_factual_correct_count"],
            "strict_world_accuracy": summary["strict_world_accuracy"],
            "nll": summary["mean_gold_nll"], "signed_margin": summary["factual_changed_margin"]}


def differences(arm, reference):
    target_follow = (arm[:, :, :2] > 0).all(axis=(2, 3)).astype(np.float64)
    reference_follow = (reference[:, :, :2] > 0).all(axis=(2, 3)).astype(np.float64)
    correct = target_follow - reference_follow
    delta = arm[:, :, :2] - reference[:, :, :2]
    margins = delta.mean(axis=(2, 3))
    nll = (np.logaddexp(0, -arm) - np.logaddexp(0, -reference)).mean(axis=(2, 3))
    return {"follow": correct, "signed_margin": margins, "nll": nll}


def contrast(effect, draws):
    report, bootstrap = {}, {}
    for metric, seed_group in effect.items():
        grouped = seed_group.mean(axis=0)
        estimates = grouped[draws].mean(axis=1)
        report[metric + "_change"] = float(grouped.mean())
        report[metric + "_95_interval"] = np.quantile(estimates, (.025, .975)).tolist()
        report[metric + "_by_seed"] = seed_group.mean(axis=1).tolist()
        bootstrap[metric] = estimates - grouped.mean()
    return report, bootstrap


def fact_geometry(records, layer, site):
    rows = [row["fact_geometry"][layer][site] for row in records]
    energy = {field: math.fsum(float(row[field]) for row in rows)
              for field in ("f_sq", "p_sq", "dot_fp", "flash_sham_sq", "protected_sham_sq")}
    if not all(map(math.isfinite, energy.values())) or min(energy[field] for field in energy if field != "dot_fp") < 0:
        raise ValueError("invalid residual contrast energies")
    f_sq, p_sq, dot = (energy[field] for field in ("f_sq", "p_sq", "dot_fp"))
    if f_sq <= 0 or p_sq <= 0:
        raise ValueError("both models require measurable fact contrasts")
    coefficient = dot / f_sq
    cosine = dot / math.sqrt(f_sq * p_sq)
    if abs(cosine) > 1 + 1e-8:
        raise ValueError("contrast energies violate Cauchy-Schwarz")
    return {"protected_to_flash_norm_ratio": math.sqrt(p_sq / f_sq),
            "contrast_cosine": max(-1., min(1., cosine)),
            "flash_aligned_fraction": coefficient,
            "off_axis_norm_relative_to_flash": math.sqrt(max(0., p_sq / f_sq - coefficient**2)),
            "flash_sham_to_fact_norm_ratio": math.sqrt(energy["flash_sham_sq"] / f_sq),
            "protected_sham_to_fact_norm_ratio": math.sqrt(energy["protected_sham_sq"] / p_sq)}


def dose(records, layer, arm):
    collected = defaultdict(list)
    undefined = defaultdict(int)
    for row in records:
        for world in ("factual", "changed", "sham"):
            raw = row["diagnostics"][world][layer][arm]
            for field, values in raw.items():
                if type(values) in (bool, int, float):
                    collected[field].append(float(values))
                if isinstance(values, list) and all(value is None or type(value) in (bool, int, float)
                                                     for value in values):
                    collected[field].extend(float(value) for value in values if value is not None)
                    undefined[field] += sum(value is None for value in values)
    report = {}
    for field, values in collected.items():
        if values:
            if not all(map(math.isfinite, values)):
                raise ValueError("nonfinite patch diagnostics")
            report[field] = {"count": len(values), "undefined": undefined[field],
                             "mean": float(np.mean(values)), "median": float(np.median(values)),
                             "range_5_95": np.quantile(values, (.05, .95)).tolist()}
    return report


def reduce(tapes, keys, layout_sha):
    if (tuple(tape["seed"] for tape in tapes) != SEEDS or len(keys) != HELD
            or len({key["id"] for key in keys}) != HELD or len({key["family"] for key in keys}) != HELD):
        raise ValueError("expected the frozen seed and independent source roster")
    labels = {key["id"]: {world["role"]: world["expected"] for world in key["worlds"]} for key in keys}
    indexed = []
    for tape in tapes:
        if (tape["protocol"] != PROTOCOL or tape["layout_manifest_sha256"] != layout_sha
                or tape["stock_and_self_replay_exact"] is not True or tuple(tape["layers"]) != LAYERS
                or set(tape["arms"]) != set(ARMS)):
            raise ValueError("a patch tape does not match the locked source or protocol")
        records = {record["id"]: record for record in tape["records"]}
        if len(tape["records"]) != HELD or set(records) != set(labels):
            raise ValueError("every frozen pair must receive the entire patch grid")
        if any(records[key]["expected"] != target for key, target in labels.items()):
            raise ValueError("answer labels changed in a patch tape")
        indexed.append(records)

    def build(arm, layer=None):
        def margins(record):
            return {role: world[arm] if layer is None else world["layers"][layer][arm]
                    for role, world in record["raw_margins"].items()}

        return np.asarray([[sign_margins(margins(records[key]), target) for key, target in labels.items()]
                           for records in indexed])

    flat = [row for table in indexed for row in table.values()]
    draws = np.random.default_rng(441532).integers(HELD, size=(20_000, HELD))
    baseline_panels = {arm: build(arm) for arm in ("flash", "protected")}
    sites, contrasts, geometry, diagnostics = {}, {}, {}, {}
    primary_bootstrap = {}
    for number in LAYERS:
        layer = str(number)
        panels = {arm: build(arm, layer) for arm in ARMS}
        sites[layer] = {arm: compact_summary(panel, draws) for arm, panel in panels.items()}
        geometry[layer] = {site: fact_geometry(flat, layer, site) for site in ("cell", "answer")}
        diagnostics[layer] = {arm: dose(flat, layer, arm) for arm in ARMS}
        contrasts[layer] = {}
        for name, (target, control) in CONTRASTS.items():
            reference = panels[control] if control in panels else baseline_panels[control]
            report, bootstrap = contrast(differences(panels[target], reference), draws)
            contrasts[layer][name] = report
            if name in ("cell_over_control", "answer_over_control"):
                primary_bootstrap[layer, name] = bootstrap

    for metric in ("follow", "signed_margin", "nll"):
        maximum = np.max(np.abs([bootstrap[metric] for bootstrap in primary_bootstrap.values()]), axis=0)
        half_width = float(np.quantile(maximum, .95))
        for layer, name in primary_bootstrap:
            estimate = contrasts[layer][name][metric + "_change"]
            contrasts[layer][name][metric + "_95_simultaneous_interval"] = [estimate - half_width, estimate + half_width]

    return {"protocol": PROTOCOL, "layout_manifest_sha256": layout_sha, "groups": HELD,
            "seeds": list(SEEDS), "jobs": [tape["job_id"] for tape in tapes],
            "baselines": {arm: compact_summary(panel, draws) for arm, panel in baseline_panels.items()},
            "sites": sites, "contrasts": contrasts, "fact_geometry": geometry, "patch_diagnostics": diagnostics,
            "intervals": "20,000 paired source-component resamples, three fitted seeds fixed"}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    stage = args.stage
    manifest = stage / "short.safe.json"
    key = stage / "short.key.private.json"
    if json.loads(manifest.read_bytes())["key_sha256"] != digest(key):
        raise ValueError("the grading key does not match the frozen layout")
    tapes = [owner_read(stage / f"residual-patch-{seed}.private.json") for seed in SEEDS]
    result = reduce(tapes, owner_read(key)["rows"], digest(manifest))
    write_fresh(stage / "residual-patch.safe.json", result)


if __name__ == "__main__":
    main()
