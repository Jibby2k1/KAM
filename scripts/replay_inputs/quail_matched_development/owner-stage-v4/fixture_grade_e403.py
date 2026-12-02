"""Exercise E403 custody gates and all prespecified metrics using generated artifacts."""

from argparse import ArgumentParser
from collections import Counter
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import grade_e403 as g
import project_e403 as p

TYPES = ("Temporal_order", "Event_duration", "Factual", "Character_identity", "Causality",
         "Entity_properties", "Belief_states", "Subsequent_state", "Unanswerable")
GROUPS, COMPONENTS, N = 4, 3, 20


def rejects(fn, reason):
    try:
        fn()
    except p.Stop as error:
        assert str(error) == reason, (str(error), reason)
    else:
        raise AssertionError(reason)


def make_original(tokenizer):
    dev, key = [], {}
    for group in range(GROUPS):
        text_key = 0 if group == 3 else group
        for j in range(5):
            qid = f"gen{group}_{j:02d}"
            kind = TYPES[j] if j < 2 else TYPES[2 + (group * 3 + j - 2) % 7]
            row = {"id": qid, "context_id": f"genre-{group}", "domain": f"genre-{group}",
                   "context": f"Generated carrier {text_key}. A runner left after lunch.",
                   "question": f"Generated question {group} {j}?", "answers": ["a", "b", "c", "d"],
                   "question_type": kind, "correct_answer_id": (group + j) % 4}
            dev.append(row)
            key[qid] = row["correct_answer_id"]
    raw_rich = b"".join(p.encode({**r, "correct_answer_id": str(r["correct_answer_id"])})
                        for r in reversed(dev))
    rich = g.parse_author_rich(raw_rich, questions=N, contexts=GROUPS, components=COMPONENTS)
    raw_blind = b"".join(p.encode({k: v for k, v in row.items()
                                   if k not in ("correct_answer_id", "question_type")}) for row in dev)
    blind = p.parse(raw_blind, rich=False, questions=N, contexts=GROUPS, components=COMPONENTS)
    wire, index = p.build(blind, tokenizer)
    return raw_blind, blind, wire, index, key, rich


def make_predictions(root, receipt, receipt_pin, registry, wire, key, index):
    stage_pin = "a" * 64
    root.mkdir(mode=0o700)
    summary = []
    common = SimpleNamespace(receipt_sha256=receipt_pin, stage_sha256=stage_pin)
    for slot, model in enumerate(g.SLOTS):
        run = root / f"run-{slot:02d}"
        run.mkdir(mode=0o700)
        binding = g.binding(receipt, receipt_pin, stage_pin, slot)
        timed = [{**geom, "checks": dict.fromkeys(g.CHECKS, True), "reference_max_abs_error": 0.0,
                  "timed_seconds": [0.1, 0.2]} for geom in receipt["geometry"]]
        setup = 2.0
        projected = setup + 1.30 * sum((geo["batches"] + 1) * max(geo["timed_seconds"])
                                      for geo in timed) + 60
        memory = {"peak_allocated_bytes": 1_000_000, "peak_reserved_bytes": 2_000_000}
        admission = {**binding, "native_wire_opened_before_admission": False, "memory": memory,
                     "setup_s": setup, "projected_s": projected, "qualification": timed}
        admission_pin = g.write_new(run / "admission.json", admission)
        prediction = []
        for coord in wire:
            ordinal, mode = coord["ordinal"], coord["mode"]
            mode_width = next(width for width in g.WIDTHS if width >= len(coord["tokens"]))
            qid = index[ordinal]["author_id"]
            gold = key[qid]
            j = ordinal % 5
            correct = (slot == 0 or (slot % 2 == 1 and (mode.startswith("full-") or j == 1)))
            canonical_pick = gold if correct else (gold + 1) % 4
            rendered_pick = p.MIRROR[canonical_pick] if mode.endswith("-mirror") else canonical_pick
            logits = [2.0 if i == rendered_pick else -1.0 for i in range(4)]
            prediction.append({"ordinal": ordinal, "mode": mode, "bucket": mode_width, "logits": logits})
        timing = [{k: lane[k] for k in ("mode", "width", "batches")} |
                  {"first_batch_exact": True, "summed_seconds": 2.0} for lane in receipt["geometry"]]
        clock = dict.fromkeys(g.MODES, 0.0)
        for line in timing:
            clock[line["mode"]] += line["summed_seconds"]
        predict = {**binding, "admission_sha256": admission_pin, "registry_sha256": g.REGISTRY,
                   "adapter_sha256": registry[model]["adapter_sha256"],
                   "frozen_model_sha256": g.digest(registry[model]["model_fingerprints"].encode()),
                   "application_s": 64.0, "memory": memory, "logits": prediction, "timing": timing}
        pred_pin = g.write_new(run / "predictions.json", predict)
        terminal = {**binding, "status": "complete", "rows": len(wire), "native_key_accessed": False,
                    "admission_sha256": admission_pin, "predictions_sha256": pred_pin}
        terminal_pin = g.write_new(run / "terminal.json", terminal)
        summary.append({"slot": slot, "model_key": model, "terminal_sha256": terminal_pin,
                        "predictions_sha256": pred_pin, "admission_sha256": admission_pin,
                        "adapter_sha256": predict["adapter_sha256"],
                        "frozen_model_sha256": predict["frozen_model_sha256"],
                        "maximum_generated_reference_difference": 0.0,
                        "generated_budget_s": projected, "application_s": predict["application_s"],
                        "memory": memory, "scoring_s_per_mode": clock})
    safe = {"study": g.STUDY, "protocol_sha256": g.PROTOCOL, "stage_sha256": stage_pin,
            "reader_receipt_sha256": receipt_pin, "registry_sha256": g.REGISTRY,
            "wire_sha256": receipt["wire_sha256"], "questions": len(key),
            "seven_frozen_readers_complete": True, "all_terminals_admitted_before_numeric_results": True,
            "author_labels_accessed_or_exported": False, "per_item_results_exported": False, "readers": summary}
    return safe, common


def check_grade(root, lock, tokenizer, checkpoint):
    raw, blind, wire, index, key, rich = make_original(tokenizer)
    registry = g.verified_registry(checkpoint)
    source_obj = lock["objects"]["author_blind"]
    # Synthetic raw and wire can exercise all owner checks without a native source file.
    artifacts = p.outputs(p.digest(raw), source_obj["git_blob_sha1"], source_obj["bytes"],
                          blind, wire, index, lock["reader"]["tokenizer_files"])
    owner = root / "owner"
    p.store_outputs(owner, artifacts)
    receipt_path = owner / "reader-stage/reader-receipt.json"
    receipt_pin = g.digest(receipt_path.read_bytes())
    receipt = g.read_json(receipt_path, 32768, receipt_pin)
    results = root / "results"
    safe, args = make_predictions(results, receipt, receipt_pin, registry, wire, key, index)
    args.results = results
    args.reader_receipt = receipt_path
    args.seal = root / "sealed.safe.json"
    args.seal_sha256 = g.write_new(args.seal, safe)
    args.owner = owner
    args.checkpoint_registry = checkpoint
    args.source_sha256 = g.digest((owner / "source.safe.json").read_bytes())
    scores, receipt, _, buckets = g.reopen_scores(args, registry, n=N)
    rows, receipt_safe = g.source_index(args, receipt, lock, buckets, questions=N,
                                        contexts=GROUPS, components=COMPONENTS)
    assert receipt_safe["context_components"] == 3 and receipt_safe["author_contexts"] == 4
    broken_buckets = [*buckets]
    broken_buckets[0] = 128 if buckets[0] != 128 else 256
    rejects(lambda: g.source_index(args, receipt, lock, broken_buckets, questions=N,
                                  contexts=GROUPS, components=COMPONENTS),
            "prediction_buckets_disagree_with_original_wire")
    typed = {item.qid: item.question_type for item in rich}
    grouped = {kind: {qid: str(value) for qid, value in key.items() if typed[qid] == kind}
               for kind in TYPES}
    parsed_key, decoded_types = g.parse_keys(p.encode(grouped), [r["author_id"] for r in rows])
    assert parsed_key == key and decoded_types == typed
    joined = g.join_labels(rows, parsed_key, rich, decoded_types)
    assert len(joined) == N and len(set(row[1] for row in joined)) == 3
    assert len(set(row[4] for row in joined)) == 4
    assert Counter(row[2] for row in joined)["Temporal_order"] == 4
    assert Counter(row[2] for row in joined)["Event_duration"] == 4
    alternate_answer = dict(key)
    qid = next(iter(alternate_answer))
    alternate_answer[qid] = (alternate_answer[qid] + 1) % 4
    rejects(lambda: g.join_labels(rows, alternate_answer, rich, decoded_types), "author_key_or_exact_option_witness_disagrees")
    no_digit = {**grouped, typed[qid]: {**grouped[typed[qid]], qid: True}}
    other_type = next(kind for kind in grouped if kind != typed[qid])
    repeated = {**grouped, other_type: {**grouped[other_type], qid: str(key[qid])}}
    for wrong in (key, no_digit, repeated):
        rejects(lambda: g.parse_keys(p.encode(wrong), list(key)), "author_key_identity_or_denominator")
    wrong_type = {**decoded_types, qid: other_type}
    rejects(lambda: g.join_labels(rows, key, rich, wrong_type), "author_key_or_exact_option_witness_disagrees")
    results = g.aggregate(scores, joined)
    primary = results["prespecified_scope_results"]["all"]
    assert results["exact_text_components"] == 3 and results["author_contexts"] == 4
    assert primary["fixed_seed_mean_deltas"]["native_accuracy_delta"] == 1
    assert primary["fixed_seed_mean_deltas"]["architecture_visibility_did"] == 0.8
    assert primary["paired_whole_context_bootstrap"]["native_accuracy_delta"]["interval_95"] == [1.0, 1.0]
    assert primary["author_context_bootstrap_sensitivity"]["native_accuracy_delta"]["interval_95"] == [1.0, 1.0]
    order = results["prespecified_scope_results"]["Temporal_order"]
    span = results["prespecified_scope_results"]["Event_duration"]
    assert order["fixed_seed_mean_deltas"]["architecture_visibility_did"] == 1
    assert span["fixed_seed_mean_deltas"]["architecture_visibility_did"] == 0
    assert order["fixed_seed_mean_deltas"]["subtype_vs_rest_visibility_interaction"] == 0.25
    assert span["fixed_seed_mean_deltas"]["subtype_vs_rest_visibility_interaction"] == -1.0
    assert all(points["strict_both_full_layouts"] == points["full_native_accuracy"]
               for points in primary["model_scores"].values())
    tie = g.score([[0.0] * 4] * 4, 0)
    assert tie[:6] == (1, 1, 1, 1, 1, 1) and all(math.isclose(x, math.log(4)) for x in tie[6:10])
    assert b"gen0_00" not in g.encode(results)
    partial = copy.deepcopy(safe)
    partial["readers"] = partial["readers"][:-1]
    args.seal_sha256 = g.write_new(root / "incomplete.safe.json", partial)
    args.seal = root / "incomplete.safe.json"
    with patch.object(p, "author_bytes", side_effect=AssertionError("key read on partial seal")):
        rejects(lambda: g.reopen_scores(args, registry, n=N), "prediction_only_seal_scope_changed")


def main():
    cli = ArgumentParser()
    cli.add_argument("--tokenizer", type=Path, required=True)
    cli.add_argument("--checkpoint-registry", type=Path, required=True)
    args = cli.parse_args()
    lock = p.stage()
    tok = p.tokenizer_for(args.tokenizer, lock)
    with TemporaryDirectory(prefix="e403-generated-grading-") as d:
        check_grade(Path(d), lock, tok, args.checkpoint_registry)
    print(g.encode({"generated_owner_grade_pass": True, "rows": N, "readers": 7,
                    "native_questions_or_key_read": False, "primary_components": COMPONENTS,
                    "author_components": GROUPS, "bootstrap_draws": g.BOOTSTRAP_DRAWS}).decode(), end="")


if __name__ == "__main__":
    main()
