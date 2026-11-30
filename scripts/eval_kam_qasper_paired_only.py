#!/usr/bin/env python3
"""Replay a development-selected pair-only score on the frozen QASPER test states."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_kam_qasper_sufficiency_controls import auc, fixed_panel_frontier
from audit_kam_natural_data import digest
from fit_kam_qasper_sufficiency import FIELDS, MAX_CAL_LOSS, PROBE, WINDOW, collect, matrix
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, NATIVE, PROTOCOL, SEEDS, keyed, read
from summarize_kam_qasper_abstention import best, calibrated, sweep
from summarize_kam_qasper_open_answer import contrasts


NAME = PROTOCOL + "-paired-only-readout"


def score(work, root, source, checkpoints, objective, seed):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import audit_prompt, edited_batches, projection, runtime_sha256, state
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU

    manifest, choice = work/"manifest.json", work/"choice.json"
    frozen = read(choice)
    specced = read(objective)
    assert specced["fit_sha256"] == frozen["fit_sha256"]
    assert specced["raw_sha256"] == frozen["raw_sha256"]
    assert frozen["manifest_sha256"] == digest(manifest)
    assert frozen["runtime_sha256"] == runtime_sha256()
    spec = read(manifest)
    arm = specced["outcomes"]["paired-only"]
    test = work/"test.json"
    assert digest(test) == spec["files_sha256"]["test"]
    rows = read(test)
    assert [r["question_id"] for r in rows] == [r["question_id"] for r in spec["cases"]["test"]]
    assert torch.cuda.get_device_name() == GPU

    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == frozen["adapter_sha256"][str(seed)]
        attention = RaggedAttention(model)
        attention.mode = WINDOW
        stack.context(None, False)
        transform = projection(model.config.hidden_size)
        weight = torch.tensor(arm["weights"], device="cuda", dtype=torch.float32)
        bias = torch.tensor(arm["bias"], device="cuda", dtype=torch.float32)
        prior_weight = torch.tensor(frozen["weights"], device="cuda", dtype=torch.float32)
        prior_bias = torch.tensor(frozen["bias"], device="cuda", dtype=torch.float32)
        folded = (transform.double() @ weight.double()).float()

        def evidence(features):
            return features @ weight + bias

        records, causal = [], None
        with attention.installed():
            for start in range(0, len(rows), BATCH):
                current = rows[start:start+BATCH]
                assert all(keyed(row["ids"]) == row["input_sha256"] for row in current)
                data, indices, cursor, lengths = batch_tokens(attention, current)
                if start == 0:
                    causal = audit_prompt(model, data, indices, cursor, lengths, transform)
                hidden = state(model, data, indices, cursor-1).float()
                feature = hidden @ transform
                values = torch.stack((evidence(feature), hidden @ folded + bias, feature @ prior_weight + prior_bias), dim=1).tolist()
                records.extend({"question_id": row["question_id"], "score": raw, "folded_score": fast, "repeated_joint": prior}
                               for row, (raw, fast, prior) in zip(current, values, strict=True))
            edits = edited_batches(attention, model, rows, transform, evidence, spec["abstention_ids"][0], "test")
    write_json(work/f"paired-only-{seed}.json", {"protocol": NAME, "seed": seed, "gpu": GPU,
              "manifest_sha256": digest(manifest), "objective_sha256": digest(objective), "choice_sha256": digest(choice),
              "adapter_sha256": receipt["adapter_sha256"], "source_sha256": digest(Path(__file__)),
              "causal": causal, "records": records, "edited": edits})


def summary(work, manifest, choice, objective):
    cases, records, primary_edits, _, _, adapters, hpg_hashes = collect(work, manifest, "test", choice)
    arm = read(objective)["outcomes"]["paired-only"]
    native = np.array([r["cohort"] == NATIVE for r in cases])
    labels = np.array([r["support_depth"] for r in cases])
    edited_cases = [r for r in cases if "views_sha256" in r]
    clipped = np.array([r["cropped"] for r in cases])
    probe_rows, edit_rows, secondary_hashes = [], [], {}
    for seed in SEEDS:
        path = work/f"paired-only-{seed}.json"
        packet = read(path)
        assert (packet["protocol"], packet["seed"]) == (NAME, seed)
        assert (packet["manifest_sha256"], packet["choice_sha256"], packet["objective_sha256"]) == (
            digest(manifest), digest(choice), digest(objective))
        assert packet["adapter_sha256"] == adapters[seed][0]
        assert packet["causal"] == {"hidden": 4*4096, "logits": 4*128256}
        assert [r["question_id"] for r in packet["records"]] == [r["question_id"] for r in cases]
        assert [r["question_id"] for r in packet["edited"]] == [r["question_id"] for r in edited_cases]
        probe_rows.append(packet["records"])
        edit_rows.append(packet["edited"])
        secondary_hashes[path.stem] = digest(path)

    def values(source, key):
        return np.array([[r[key] for r in rows] for rows in source])

    score_values = values(probe_rows, "score")
    folded = values(probe_rows, "folded_score")
    baseline = {key: matrix(cases, records, WINDOW, key) for key in FIELDS}
    primary = matrix(cases, records, PROBE, "score")
    repeated = values(probe_rows, "repeated_joint")
    repeat_error = float(np.max(np.abs(repeated-primary)))
    assert repeat_error <= 1e-5
    threshold = arm["locked_calibration_choice"]["threshold"]
    outputs = calibrated(baseline, score_values, threshold, native, len(read(manifest)["abstention_ids"]))
    removed, sham = values(edit_rows, "removed"), values(edit_rows, "sham")
    direction = (removed > sham).astype(float) + .5*(removed == sham)
    pair_labels = np.array([r["support_depth"] for r in edited_cases])
    comparisons = {}
    for key, suffix in (("joint", ""), ("original_margin", "_margin")):
        delta = np.array([[primary_edits[seed][r["question_id"]]["removed"+suffix] -
                           primary_edits[seed][r["question_id"]]["sham"+suffix] for r in edited_cases] for seed in SEEDS])
        comparator = (delta > 0).astype(float) + .5*(delta == 0)
        comparisons[key] = contrasts(direction-comparator, pair_labels)
    frontier = fixed_panel_frontier(score_values, native, baseline["abstained"], baseline["answer_f1"])
    reference = frontier["cheapest_observed_cutoff_at_five_points"]
    if reference is not None:
        decision = score_values[:, native] >= reference["threshold"]
        gains = decision & ~baseline["abstained"][:, native]
        reference["additional_outcomes_by_seed"] = gains.sum(axis=1).tolist()
        reference["additional_outcomes_per_paper_histogram"] = dict(Counter(map(int, gains.sum(axis=0))))
    cal_cases, cal_records, _, _, _, _, _ = collect(work, manifest, "calibration")
    cal_native = np.array([r["cohort"] == NATIVE for r in cal_cases])
    cal_features = matrix(cal_cases, cal_records, WINDOW, "features")
    cal_scores = cal_features @ np.array(arm["weights"]) + arm["bias"]
    cal_base = {key: matrix(cal_cases, cal_records, WINDOW, key) for key in FIELDS}
    mean_only = best(sweep(cal_base, cal_scores, cal_native), MAX_CAL_LOSS, float("inf"))
    return {"protocol": NAME, "primary_test_sha256": hpg_hashes, "raw_sha256": secondary_hashes,
            "objective_sha256": digest(objective), "threshold": threshold,
            "native_abstention": float(outputs["abstained"][:, native].mean()),
            "supported_f1": float(outputs["answer_f1"][:, ~native].mean()),
            "native_delta": contrasts((outputs["abstained"].astype(float)-baseline["abstained"])[:, native], labels[native]),
            "f1_delta": contrasts((outputs["answer_f1"]-baseline["answer_f1"])[:, ~native], labels[~native]),
            "pair_direction": contrasts(direction, pair_labels),
            "pair_direction_contrasts": comparisons,
            "pair_delta": contrasts(removed-sham, pair_labels),
            "auc_by_seed": auc(score_values, native), "cropped_auc_by_seed": auc(score_values[:, clipped], native[clipped]),
            "frontier": frontier, "calibration_under_mean_only_budget": mean_only,
            "joint_score_repeat_max_abs_error": repeat_error, "fold_max_abs_error": float(np.abs(folded-score_values).max()),
            "fold_decision_disagreements": None if threshold is None else int(((folded >= threshold) != (score_values >= threshold)).sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name, paths in (("score", ("work", "root", "source", "checkpoints", "objective")),
                        ("summary", ("work", "manifest", "choice", "objective", "output"))):
        command = actions.add_parser(name)
        for path in paths:
            command.add_argument(path, type=Path)
        if name == "score":
            command.add_argument("seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.action == "score":
        score(a.work, a.root, a.source, a.checkpoints, a.objective, a.seed)
    else:
        write_json(a.output, summary(a.work, a.manifest, a.choice, a.objective))
