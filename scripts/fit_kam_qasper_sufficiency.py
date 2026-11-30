#!/usr/bin/env python3
"""Fit, lock, and audit the paper-disjoint QASPER sufficiency comparison."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, MAX_SHARD, NATIVE, PROTOCOL, READERS, SEEDS, VIEWS, read
from summarize_kam_qasper_abstention import best, calibrated, sweep
from summarize_kam_qasper_open_answer import contrasts, latency_ratios


WINDOW = "tail-32"
PROBE = "tail-32-sufficiency"
COMMON = "tail-32-margin"
INDIVIDUAL = "tail-32-margin-per-checkpoint"
COEFFICIENTS = "probe-fit"
RIDGE = .1
DIMENSIONS = 32
MAX_CAL_LOSS = .01
SEED_CAL_LOSS = .02
FIELDS = ("answer_f1", "answer_em", "abstained", "tokens", "cap", "empty")
RUNTIME = ("gpu", "torch", "transformers", "triton", "runtime_sha256", "manifest_sha256")
TIMING = ("first_seconds", "generation_seconds")


def collect(work, manifest, phase, frozen=None):
    cases = read(manifest)["cases"][phase]
    expected_choice = digest(frozen) if frozen is not None else None
    coverage = [r["question_id"] for r in cases]
    paired = [r["question_id"] for r in cases if "views_sha256" in r]
    gathered, edits, times, versions, adapters, hashes = {}, {}, {}, None, {}, {}
    modes = (*READERS, PROBE) if phase == "test" else (WINDOW,)
    for seed in SEEDS:
        gathered[seed], edits[seed], times[seed] = {}, {}, []
        for shard, at in enumerate(range(0, len(cases), MAX_SHARD)):
            path = work / f"{phase}-{seed}-{shard:02d}.json"
            packet = read(path)
            hashes[path.stem] = digest(path)
            assert (packet["protocol"], packet["phase"], packet["seed"], packet["shard"]) == (PROTOCOL, phase, seed, shard)
            assert (packet["manifest_sha256"], packet["choice_sha256"]) == (digest(manifest), expected_choice)
            identity = {field: packet[field] for field in RUNTIME}
            assert versions is None or versions == identity
            versions = identity
            current_adapter = packet["adapter_sha256"], packet["fit_receipt_sha256"]
            assert seed not in adapters or adapters[seed] == current_adapter
            adapters[seed] = current_adapter
            qids = coverage[at:at+MAX_SHARD]
            assert [qid for row in packet["batches"] for qid in row["question_ids"]] == qids
            assert [n for row in packet["batches"] for n in row["prompt_tokens"]] == [
                r["input_tokens"] for r in cases[at:at+MAX_SHARD]]
            assert set(packet["checks"]) == (set(READERS) if phase == "test" else {WINDOW})
            for check in packet["checks"].values():
                assert check == {"hidden": BATCH * 4096, "logits": BATCH * 128256}
            tuples = {}
            for row in packet["records"]:
                key = row["question_id"], row.get("policy", WINDOW)
                assert key not in tuples
                assert phase == "train" or (0 <= row["answer_f1"] <= 1 and row["cap"] == (row["tokens"] == 24))
                assert "features" not in row or (len(row["features"]) == DIMENSIONS and np.isfinite(row["features"]).all())
                tuples[key] = row
            assert set(tuples) == set(product(qids, modes))
            gathered[seed].update(tuples)
            expected_ids = set(paired) & set(qids) if phase != "calibration" else set()
            assert len(packet["edited"]) == len(expected_ids)
            assert {r["question_id"] for r in packet["edited"]} == expected_ids
            for row in packet["edited"]:
                assert all(np.isfinite(row[view]).all() and np.isfinite(row[view+"_margin"]) for view in VIEWS[1:])
                if phase == "train":
                    assert all(len(row[view]) == DIMENSIONS for view in VIEWS[1:])
                edits[seed][row["question_id"]] = row
            for i, row in enumerate(packet["batches"]):
                rotate = (at//BATCH + i + SEEDS.index(seed)) % len(modes)
                assert tuple(row["modes"]) == modes[rotate:] + modes[:rotate]
                assert set(row["timing"]) == (set(modes) if phase != "train" else set())
                for value in row["timing"].values():
                    assert 0 < value["first_seconds"] <= value["generation_seconds"]
                times[seed].append(row["timing"])
    return cases, gathered, edits, times, versions, adapters, hashes


def matrix(cases, records, mode, key):
    return np.array([[records[seed][r["question_id"], mode][key] for r in cases] for seed in SEEDS])


def train_model(work, manifest):
    cases, records, edited, _, versions, adapters, hashes = collect(work, manifest, "train")
    native = np.array([r["cohort"] == NATIVE for r in cases])
    projection = matrix(cases, records, WINDOW, "features").reshape(-1, DIMENSIONS)
    training_label = np.tile(np.where(native, 1., -1.), len(SEEDS))
    assert set(training_label) == {-1., 1.}
    center = projection.mean(axis=0)
    scale = np.maximum(projection.std(axis=0), .1)
    features = (projection-center)/scale
    pairs = np.array([np.subtract(r["removed"], r["sham"])
                      for seed in SEEDS for r in edited[seed].values()]) / scale
    assert pairs.ndim == 2 and pairs.shape[1] == DIMENSIONS
    class_weights = np.where(training_label == 1, .5/(training_label == 1).sum(),
                            .5/(training_label == -1).sum())

    def objective(theta):
        w, b = theta[:-1], theta[-1]
        native_gap = training_label * (features @ w + b)
        pair_gap = pairs @ w
        supervised = .5 * (class_weights @ np.logaddexp(0., -native_gap))
        ranking = .5 * np.logaddexp(0., -pair_gap).mean()
        loss = supervised + ranking + .5 * RIDGE * (theta @ theta)
        d = -.5 * class_weights * training_label * expit(-native_gap)
        p = -.5 * expit(-pair_gap) / len(pair_gap)
        return loss, np.r_[d @ features + p @ pairs, d.sum()] + RIDGE * theta

    result = minimize(objective, np.zeros(DIMENSIONS+1), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 500})
    norm = float(np.linalg.norm(result.jac))
    assert result.success and norm < 1e-7, (result.message, norm)
    weights = result.x[:-1]/scale
    bias = result.x[-1] - weights @ center
    return {"protocol": PROTOCOL, "fit_panel": "train", **versions, "ridge": RIDGE,
            "weights": weights.astype(np.float32).tolist(), "bias": float(np.float32(bias)),
            "loss": float(result.fun), "gradient_l2": norm, "parameter_error_bound": norm/RIDGE,
            "fit_native_papers": int(native.sum()), "fit_supported_papers": int((~native).sum()),
            "fit_edited_seed_pairs": len(pairs), "raw_sha256": hashes,
            "adapter_sha256": {str(seed): key[0] for seed, key in adapters.items()},
            "fit_receipt_sha256": {str(seed): key[1] for seed, key in adapters.items()}}


def checkpoint_sweep(base, margin, native):
    choices = [sweep({k: x[index:index+1] for k, x in base.items()},
                     margin[index:index+1], native) for index in range(len(SEEDS))]
    allowed = [[row for row in rows if row["supported_f1_loss"] <= SEED_CAL_LOSS] for rows in choices]
    eligible = []
    for values in product(*allowed):
        loss = sum(row["supported_f1_loss"] for row in values) / len(values)
        if loss <= MAX_CAL_LOSS + 1e-12:
            eligible.append((-sum(row["new_native_abstentions"] for row in values), loss,
                             sum(row["new_supported_abstentions"] for row in values), values))
    gain, loss, false, choices = min(eligible, key=lambda x: x[:3])
    return {"thresholds": [row["threshold"] for row in choices], "new_native_abstentions": -gain,
            "new_supported_abstentions": false, "supported_f1_loss": loss, "choice_by_seed": list(choices)}


def calibrate(work, manifest, fit_path):
    fit = read(fit_path)
    assert fit == train_model(work, manifest)
    cases, records, _, _, versions, adapters, hashes = collect(work, manifest, "calibration")
    assert all(fit[k] == versions[k] for k in RUNTIME)
    assert {str(seed): key[0] for seed, key in adapters.items()} == fit["adapter_sha256"]
    base = {field: matrix(cases, records, WINDOW, field) for field in FIELDS}
    native = np.array([r["cohort"] == NATIVE for r in cases])
    features = matrix(cases, records, WINDOW, "features")
    probe = features @ np.array(fit["weights"]) + fit["bias"]
    margin = matrix(cases, records, WINDOW, "margin")
    cutoffs = {}
    for key, values in ((PROBE, probe), (COMMON, margin)):
        found = best(sweep(base, values, native), MAX_CAL_LOSS, SEED_CAL_LOSS)
        if key == PROBE and found["threshold"] is not None:
            observed = found["threshold"]
            lower = values[values < observed]
            threshold = (observed + lower.max())/2 if lower.size else observed - 1.
            assert np.array_equal(values >= threshold, values >= observed)
            found = found | {"threshold": float(threshold), "observed_threshold": observed}
        cutoffs[key] = found
    cutoffs[INDIVIDUAL] = checkpoint_sweep(base, margin, native)
    return {"protocol": PROTOCOL, "fit_panels": ["train", "calibration"], **versions,
            "fit_sha256": digest(fit_path), "raw_sha256": fit["raw_sha256"] | hashes,
            "adapter_sha256": fit["adapter_sha256"], "fit_receipt_sha256": fit["fit_receipt_sha256"],
            "weights": fit["weights"], "bias": fit["bias"], "cutoffs": cutoffs,
            "calibration_native_papers": int(native.sum()), "calibration_supported_papers": int((~native).sum()),
            "calibration_base_native": float(base["abstained"][:, native].mean()),
            "calibration_base_f1": float(base["answer_f1"][:, ~native].mean())}


def summary(work, manifest, fit_path, choice_path):
    frozen = read(choice_path)
    assert frozen == calibrate(work, manifest, fit_path)
    cases, records, edited, telemetry, versions, adapters, hashes = collect(work, manifest, "test", choice_path)
    assert all(frozen[k] == versions[k] for k in RUNTIME)
    assert {str(seed): key[0] for seed, key in adapters.items()} == frozen["adapter_sha256"]
    native = np.array([r["cohort"] == NATIVE for r in cases])
    labels = np.array(["native" if r["cohort"] == NATIVE else "multi" if r["support_depth"] > 1 else "single"
                       for r in cases])
    outputs = {mode: {field: matrix(cases, records, mode, field) for field in FIELDS} for mode in (*READERS, PROBE)}
    score = matrix(cases, records, PROBE, "score")
    margin = matrix(cases, records, WINDOW, "margin")
    threshold = frozen["cutoffs"][PROBE]["threshold"]
    assert np.isfinite(score).all() and np.isfinite(margin).all()
    forced = matrix(cases, records, PROBE, "forced")
    expected = np.zeros_like(forced) if threshold is None else score >= threshold
    assert np.array_equal(forced, expected)
    marker = len(read(manifest)["abstention_ids"])
    baseline = outputs[WINDOW]
    probe = outputs[PROBE]
    for field in FIELDS:
        assert np.array_equal(probe[field][~forced], baseline[field][~forced]), field
    assert np.all(probe["abstained"][forced]) and not np.any(probe["tokens"][forced])
    assert np.array_equal(probe["answer_f1"][forced], np.broadcast_to(native, forced.shape)[forced])

    outputs[COMMON] = calibrated(baseline, margin, frozen["cutoffs"][COMMON]["threshold"], native, marker)
    thresholds = frozen["cutoffs"][INDIVIDUAL]["thresholds"]
    outputs[INDIVIDUAL] = {k: np.concatenate([calibrated({key: x[i:i+1] for key, x in baseline.items()},
                                       margin[i:i+1], th, native, marker)[k]
                                for i, th in enumerate(thresholds)]) for k in FIELDS}
    table = {}
    timing = {}
    for mode, cell in outputs.items():
        table[mode] = {"native_abstention": float(cell["abstained"][:, native].mean()),
                       "supported_f1": float(cell["answer_f1"][:, ~native].mean()),
                       "supported_false_abstention": float(cell["abstained"][:, ~native].mean()),
                       "supported_em": float(cell["answer_em"][:, ~native].mean())}
        if mode in (*READERS, PROBE):
            timing[mode] = {key: np.array([[batch[mode][key] for batch in telemetry[seed]] for seed in SEEDS])
                            for key in TIMING}
            table[mode]["latency"] = {key: dict(zip(("p50", "p95"), np.quantile(x, (.5, .95)).tolist(), strict=True))
                                     for key, x in timing[mode].items()}
    effects = {}
    for control in (WINDOW, "protected", "flash", COMMON, INDIVIDUAL):
        comparator = outputs[control]
        f1 = contrasts((probe["answer_f1"]-comparator["answer_f1"])[:, ~native], labels[~native])
        rejection = contrasts((probe["abstained"].astype(float)-comparator["abstained"])[:, native], labels[native])
        effects[control] = {"supported_f1": f1, "native_abstention": rejection}
        if control in timing:
            effects[control]["latency"] = {key: latency_ratios(timing[PROBE][key]/timing[control][key]) for key in TIMING}

    edited_papers = [r for r in cases if "views_sha256" in r]
    has_edit = ["views_sha256" in r for r in cases]
    pair_labels = labels[has_edit]
    response = {}
    for policy, intact, suffix in ((PROBE, score, ""), (COMMON, margin, "_margin")):
        result = {}
        for view in VIEWS[1:]:
            result[view] = np.array([[edited[seed][r["question_id"]][view+suffix] for r in edited_papers] for seed in SEEDS])
        response[policy] = {}
        for comparison, difference in (("removed_minus_sham", result["removed"]-result["sham"]),
                                       ("removed_minus_intact", result["removed"]-intact[:, has_edit]),
                                       ("sham_minus_intact", result["sham"]-intact[:, has_edit])):
            direction = (difference > 0).astype(float) + .5 * (difference == 0)
            response[policy][comparison] = {"score_delta": contrasts(difference, pair_labels),
                                            "positive_direction_with_half_ties": contrasts(direction, pair_labels)}
        if threshold is not None and policy == PROBE:
            response[policy]["override_rate"] = {"intact": float((intact[:, has_edit] >= threshold).mean()),
                                     **{key: float((val >= threshold).mean()) for key, val in result.items()}}
    main = effects[WINDOW]
    direction = response[PROBE]["removed_minus_sham"]["positive_direction_with_half_ties"]
    native_effect, f1_effect = main["native_abstention"], main["supported_f1"]
    crop = np.array([r["cropped"] for r in cases])
    strata = {str(cropped): {"native_papers": int((native & (crop == cropped)).sum()),
                            "supported_papers": int((~native & (crop == cropped)).sum())} for cropped in (False, True)}
    for cropped, values in strata.items():
        selected = crop == (cropped == "True")
        if values["native_papers"]:
            values["native_abstention"] = {k: float(o["abstained"][:, selected & native].mean()) for k, o in outputs.items()}
        if values["supported_papers"]:
            values["supported_f1"] = {k: float(o["answer_f1"][:, selected & ~native].mean()) for k, o in outputs.items()}
    return {"protocol": PROTOCOL, **versions, "manifest": digest(manifest), "choice": digest(choice_path),
            "train_run_sha256": frozen["raw_sha256"], "raw_sha256": hashes,
            "caught_additional_native_seed_papers": int((probe["abstained"][:, native] & ~baseline["abstained"][:, native]).sum()),
            "native_papers": int(native.sum()), "supported_papers": int((~native).sum()), "paired_edit_papers": len(edited_papers),
            "modes": table, "paired_vs": effects, "by_crop": strata, "paired_evidence": response,
            "decision": {"evidence_sensitivity": direction["mean_delta"] >= .60 and direction["paired_paper_bootstrap95_given_seeds"][0] > .5,
                         "native_abstention_target": native_effect["mean_delta"] >= .05 and native_effect["paired_paper_bootstrap95_given_seeds"][0] > 0
                                                     and sum(v > 0 for v in native_effect["by_seed"]) >= 2,
                         "supported_f1_noninferiority": f1_effect["paired_paper_bootstrap95_given_seeds"][0] >= -.02}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "lock", "test"))
    for name in ("work", "manifest", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--fit", type=Path)
    cli.add_argument("--choice", type=Path)
    args = cli.parse_args()
    if args.action == "fit":
        values = train_model(args.work, args.manifest)
    elif args.action == "lock":
        values = calibrate(args.work, args.manifest, args.fit)
    else:
        values = summary(args.work, args.manifest, args.fit, args.choice)
    write_json(args.output, values)
    print(json.dumps({k: v for k, v in values.items() if k in {"decision", "cutoffs", "gradient_l2", "modes"}}, sort_keys=True))
