"""Validate the sealed transfer commitment and report paired base-unit outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pilot import (PROTOCOL, checked, config, inspect_fit, labels_for, rows_from_source, sha,
                   source_manifest, study_prereg, tile_index)

CONDITIONS = {"short_neutral": (0, 0), "short_conflict": (0, 1), "long_neutral": (1, 0), "long_conflict": (1, 1)}
CELL_A = "affine_q_affine_k"
CELL_B = "silu_q_silu_k"
CELL_K = "affine_q_silu_k"
CELL_Q = "silu_q_affine_k"


def matrix_for(scores, tile, gold):
    covered = np.abs(scores) > 1e-10
    good = covered & ((scores > 0) == gold)
    ok, seen = good[:, tile], covered[:, tile]
    # Arrays use [fit seed, base unit, length, noise, voice, role, layout].
    matrices = {}
    interim = {"row_accuracy": ok.mean(axis=(-1, -2, -3)), "row_coverage": seen.mean(axis=(-1, -2, -3)),
               "active_strict": ok[:, :, :, :, 0].all(axis=(-1, -2)),
               "passive_strict": ok[:, :, :, :, 1].all(axis=(-1, -2)),
               "both_voice_strict": ok.all(axis=(-1, -2, -3)),
               "both_voice_coverage": seen.all(axis=(-1, -2, -3))}
    for panel, (length, noise) in CONDITIONS.items():
        matrices[panel] = {name: data[:, :, length, noise].astype(np.float64) for name, data in interim.items()}
    matrices["pooled_condition_macro"] = {key: x.mean(axis=(2, 3)) for key, x in interim.items()}
    matrices["pooled_condition_macro"]["all_32_rows_strict"] = ok.all(axis=(2, 3, 4, 5, 6)).astype(np.float64)
    return matrices


def aggregate(matrix):
    return {panel: {key: {"mean": float(x.mean()), "per_fit": x.mean(axis=1).tolist(), "base_units": x.shape[1]}
                    for key, x in metrics.items()} for panel, metrics in matrix.items()}


def draws(n_seeds, n_units, verbs):
    rng = np.random.default_rng(27100137)
    count = 5000
    seeds = rng.integers(n_seeds, size=(count, n_seeds), endpoint=False)
    units = rng.integers(n_units, size=(count, n_units), endpoint=False)
    groups = sorted(set(verbs))
    member = [np.flatnonzero(np.asarray(verbs) == verb) for verb in groups]
    if len(groups) != 6 or len({len(m) for m in member}) != 1:
        raise ValueError("regenerated transfer verb-cluster geometry does not match registered sensitivity")
    group_draws = rng.integers(len(groups), size=(count, len(groups)), endpoint=False)
    cluster_units = np.asarray(member)[group_draws].reshape(count, -1)
    return seeds, units, cluster_units


def paired_delta(delta, sampled):
    seed, unit, cluster = sampled

    def percentile(index):
        values = delta[seed[:, :, None], index[:, None, :]].mean(axis=(1, 2))
        return np.quantile(values, [0.025, 0.975], method="linear").tolist()

    seed_means = delta.mean(axis=1)
    return {"mean_delta": float(delta.mean()), "paired_base_unit_and_fit_seed_95pct": percentile(unit),
            "paired_verb_cluster_and_fit_seed_95pct": percentile(cluster), "per_seed_delta": seed_means.tolist(),
            "positive_seeds": int(np.count_nonzero(seed_means > 0))}


def validate_predictions(stage, seal, spec, fit_dir, fit_hash, pre_hash):
    raw = checked(stage / "manifest.json", seal)
    result = json.loads(raw)
    required = {"protocol_sha256": PROTOCOL, "fit_selection_sha256": fit_hash, "preregistration_sha256": pre_hash,
                "reader_manifest_sha256": spec["source"]["generated_fixture_manifest_sha256"],
                "number_of_reader_rows": spec["source"]["transfer_rows"], "opened_transfer_truth": False}
    if any(result.get(field) != value for field, value in required.items()):
        raise ValueError("mismatched preregistration, transfer seal or blind claim")
    fit_info = inspect_fit(checked(fit_dir / "manifest.json", fit_hash), spec, pre_hash, fit_dir)
    archive = stage / "scores.npz"
    checked(archive, result["predictions_sha256"])
    with np.load(archive, allow_pickle=False) as store:
        scores = {key: store[key] for key in store.files}
    named = set(scores)
    expected = {"ids"} | {f"{row['mode']}-{row['cell']}-{row['seed']}" for row in fit_info["fit_rows"]}
    expected |= {f"{mode}-order_control" for mode in spec["architecture"]["evidence"]}
    if named != expected or len(set(scores["ids"].tolist())) != required["number_of_reader_rows"]:
        raise ValueError("missing or duplicated blinded outputs")
    for key in expected - {"ids"}:
        if scores[key].shape != scores["ids"].shape or not np.isfinite(scores[key]).all():
            raise ValueError("missing, nonfinite or malformed blinded vector")
    return scores, result, fit_info


def run(source, stage, seal, fit_dir, fit_hash, prereg, outcome):
    spec = config()
    pre = study_prereg(prereg)
    scores, blind, selection = validate_predictions(stage, seal, spec, fit_dir, fit_hash, pre)
    # First transfer truth read occurs after the separate blind prediction and fit receipts authenticate.
    manifest = source_manifest(source, spec)
    labels = labels_for([{"id": key} for key in scores["ids"].tolist()], rows_from_source(source, manifest, "transfer-truth.jsonl"))
    tile, units = tile_index(labels)
    tile = tile.numpy()
    if len(units) != spec["source"]["transfer_base_units"]:
        raise ValueError("unexpected transfer unit count")
    truth0 = np.asarray([row["correct_slot"] == 0 for row in labels], dtype=np.bool_)
    pairs = {key: {r["verb"] for r in labels if r["unit_id"] == key} for key in units}
    if any(len(x) != 1 for x in pairs.values()):
        raise ValueError("same transfer unit was assigned multiple verb clusters")
    sampled = draws(len(spec["training"]["paired_seeds"]), len(units), [next(iter(pairs[key])) for key in units])
    cells, evidence, seeds = spec["architecture"]["cells"], spec["architecture"]["evidence"], spec["training"]["paired_seeds"]
    results, matrices, contrasts = {}, {}, {}
    for mode in evidence:
        matrices[mode] = {}
        for cell in cells:
            vectors = np.stack([scores[f"{mode}-{cell}-{seed}"] for seed in seeds])
            matrices[mode][cell] = matrix_for(vectors, tile, truth0)
        matrices[mode]["order_control"] = matrix_for(scores[f"{mode}-order_control"][None, :], tile, truth0)
        results[mode] = {cell: aggregate(x) for cell, x in matrices[mode].items()}
        contrasts[mode] = {}
        for panel in (*CONDITIONS, "pooled_condition_macro"):
            data = {cell: matrices[mode][cell][panel]["both_voice_strict"] for cell in cells}
            differences = {"both_minus_affine": data[CELL_B] - data[CELL_A], "silu_key_minus_affine": data[CELL_K] - data[CELL_A],
                           "silu_query_minus_affine": data[CELL_Q] - data[CELL_A], "both_minus_silu_key": data[CELL_B] - data[CELL_K],
                           "factorial_interaction": data[CELL_B] - data[CELL_K] - data[CELL_Q] + data[CELL_A]}
            contrasts[mode][panel] = {label: paired_delta(delta, sampled) for label, delta in differences.items()}
    prime = contrasts["full"]["long_conflict"]["both_minus_affine"]
    passed = prime["mean_delta"] >= 0.10 and prime["paired_base_unit_and_fit_seed_95pct"][0] > 0 and prime["positive_seeds"] >= 4
    fit_summaries = {}
    for mode in evidence:
        fit_summaries[mode] = {}
        for cell in cells:
            rows = [row for row in selection["fit_rows"] if (row["mode"], row["cell"]) == (mode, cell)]
            by_age = Counter(row["selected_age"] for row in rows)
            fit_summaries[mode][cell] = {"selected_age_counts": dict(by_age),
                "selected_development_both_voice_macro": [next(age["development_both_voice_macro"] for age in row["development_trace"]
                                                               if age["age"] == row["selected_age"]) for row in rows],
                "shared_parameter_count": spec["architecture"]["parameter_count"]}
    result = {"protocol_sha256": PROTOCOL, "protocol": spec["protocol"], "preregistration_sha256": pre,
              "fit_selection_sha256": fit_hash, "blind_prediction_manifest_sha256": seal, "blind_scores_sha256": blind["predictions_sha256"],
              "primary_contrast": prime, "primary_gate_passed": bool(passed), "fits_verified": len(selection["fit_rows"]),
              "listed_fit_seeds": seeds, "row_exposures_per_fit": spec["training"]["steps"] * spec["training"]["batch_rows"],
              "transfer_source_base_units": len(units), "total_transfer_rows": len(labels), "runtime": {"device": "CPU", "torch": selection["torch"],
              "numpy": selection["numpy"], "threads": selection["threads"],
              "measured_fit_and_dev_seconds_excluding_setup_and_transfer": sum(row["fit_and_dev_wall_seconds"] for row in selection["fit_rows"])},
              "fit_checkpoint_selection": fit_summaries, "strict_both_voice_paired_contrasts": contrasts, "metrics": results}
    with outcome.open("x") as out:
        out.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


def fixture():
    values = np.ones(32, dtype=np.float64)
    truth = np.ones(32, dtype=bool)
    shape = np.arange(32).reshape(1, 2, 2, 2, 2, 2)
    exact = matrix_for(values[None, :], shape, truth)
    assert exact["short_neutral"]["both_voice_strict"].item() == 1
    values[0] = 0
    marked = matrix_for(values[None, :], shape, truth)
    assert marked["short_neutral"]["row_accuracy"].item() == 7 / 8
    assert marked["short_neutral"]["active_strict"].item() == 0
    assert marked["short_neutral"]["passive_strict"].item() == 1
    assert marked["short_neutral"]["both_voice_strict"].item() == 0
    uniform = paired_delta(np.ones((5, 48)), draws(5, 48, [str(i // 8) for i in range(48)]))
    assert uniform["paired_base_unit_and_fit_seed_95pct"] == [1.0, 1.0] and uniform["positive_seeds"] == 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    for name in ("source", "stage", "fit", "preregistration", "out"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--blind-sha256")
    p.add_argument("--fit-sha256")
    args = p.parse_args()
    if args.self_test:
        fixture()
        print("Generated strict per-voice/both-voice, abstention, paired seed and base-unit fixtures passed")
        return
    if not all((args.source, args.stage, args.fit, args.preregistration, args.out, args.blind_sha256, args.fit_sha256)):
        p.error("expected sealed study inputs and aggregate destination")
    run(args.source, args.stage, args.blind_sha256, args.fit, args.fit_sha256, args.preregistration, args.out)


if __name__ == "__main__":
    main()
