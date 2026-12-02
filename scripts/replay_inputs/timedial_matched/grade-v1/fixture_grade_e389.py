"""Generated TimeDial fixtures with independent exact top-two and resampling checks."""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import grade_e389 as grade
import metrics_e389 as metrics

N = 12
DRAW_COUNT = 1_024
MIRROR = (2, 3, 0, 1)


def fake_pin(label):
    return grade.digest(label.encode())


def make_labels():
    rows = []
    for ordinal in range(N):
        pos, neg_a, neg_b = (([0, 2], 1, 2), ([1, 3], 2, 3), ([0, 1], 0, 1))[ordinal % 3]
        other = iter((neg_a, neg_b))
        rows.append({"ordinal": ordinal, "component": fake_pin(f"group-{ordinal // 4 if ordinal < 8 else ordinal}"),
                     "original_component": fake_pin(f"restored-{ordinal // 2 if ordinal < 8 else ordinal}"),
                     "gold": pos, "negative_rules": [None if i in pos else next(other) for i in range(4)],
                     "duplicate_literals": ordinal == 0})
    return rows


def canonical_row(slot, ordinal, mode, gold):
    """Signal above non-gold in KAM full, controlled exact ties and unequal contexts."""
    values = [6 if i in gold else 2 for i in range(4)]
    if ordinal == 0 and mode.startswith("full"):
        # Canonical top-two tie must pick 0 and 2 despite different displayed distances.
        return [12, 0, 6, 6]
    if mode.startswith("hide") or slot % 2 == 0:
        if ordinal % 3:
            values[gold[0]], values[3 - gold[0]] = values[3 - gold[0]], values[gold[0]]
    if mode.endswith("mirror") and ordinal % 5 == 3:
        values = [value + (-4 if i == gold[0] else 0) for i, value in enumerate(values)]
    return values


def generated_reader(slot, key):
    logits = []
    for ordinal, mode in product(range(N), metrics.MODES):
        raw = canonical_row(slot, ordinal, mode, key[ordinal]["gold"])
        if mode.endswith("mirror"):
            raw = [raw[i] for i in MIRROR]
        logits.append({"ordinal": ordinal, "mode": mode,
                       "bucket": metrics.WIDTHS[(ordinal + metrics.MODES.index(mode)) % len(metrics.WIDTHS)],
                       "logits": raw})
    return logits


def fixture_run(root, n=N):
    source_raw = fake_pin("source bytes")
    stage = fake_pin("generated-origin-stage")
    key_rows = make_labels()
    per_slot = [generated_reader(slot, key_rows) for slot in range(len(metrics.SLOTS))]
    modes = metrics.MODES
    counts = Counter((row["mode"], row["bucket"]) for row in per_slot[0])
    geometry = [{"mode": mode, "width": width, "rows": counts[mode, width], "batches": 1}
                for mode, width in product(modes, metrics.WIDTHS)]
    receipt = {"study": metrics.STUDY, "protocol_sha256": grade.PROTOCOL, "source_lock_sha256": grade.SOURCE_LOCK,
               "source_git_blob_sha1": grade.GIT_BLOB, "tokenizer_files": grade.TOKENIZER_FILES,
               "answer_token_ids": grade.ANSWER_IDS, "rows": n * len(modes), "answer_key_transferred": False,
               "source_sha256": source_raw, "wire_sha256": fake_pin("blinded numeric wire"), "geometry": geometry}
    source = {"study": metrics.STUDY, "protocol_sha256": grade.PROTOCOL, "source_lock_sha256": grade.SOURCE_LOCK,
              "source_sha256": source_raw, "source_git_blob_sha1": grade.GIT_BLOB, "source_bytes": 1_613_806,
              "source_records": n + 342, "native_questions": n, "excluded_single_positive_extras": 342,
              "source_role": "official-test-challenge", "native_rows_exported": False, "source_top_level": "array"}
    receipt_path, source_path = root / "reader-receipt.json", root / "source.safe.json"
    receipt_pin, source_pin = grade.write_new(receipt_path, receipt), grade.write_new(source_path, source)
    commit = {"study": metrics.STUDY, "protocol_sha256": grade.PROTOCOL, "source_lock_sha256": grade.SOURCE_LOCK,
              "source_receipt_sha256": source_pin, "blind_wire_sha256": receipt["wire_sha256"],
              "reader_receipt_sha256": receipt_pin}
    custody_path, key_path = root / "custody.private.json", root / "grade-key.private.json"
    key_pin = grade.write_new(key_path, commit | {"rows": key_rows})
    custody_pin = grade.write_new(custody_path, commit | {"grade_key_sha256": key_pin,
                                                       "native_questions": n, "nonce_hex": fake_pin("nonce")})

    results = root / "results"
    results.mkdir()
    seals = []
    for slot in range(len(metrics.SLOTS)):
        out = results / f"run-{slot:02d}"
        out.mkdir()
        identity = grade.binding(receipt, receipt_pin, stage, slot)
        memory = {"peak_allocated_bytes": 39, "peak_reserved_bytes": 56}
        lanes = [row | {"checks": dict.fromkeys(sorted(grade.CHECKS), True),
                        "reference_max_abs_error": 0., "timed_seconds": [.2, .1]} for row in geometry]
        projected = 10. + 1.3 * sum((row["batches"] + 1) * .2 for row in geometry) + 60
        admission = identity | {"qualification": lanes, "memory": memory, "setup_s": 10., "projected_s": projected,
                                "native_wire_opened_before_admission": False}
        admission_pin = grade.write_new(out / "admission.json", admission)
        timing = [{k: lane[k] for k in ("mode", "width", "batches")} |
                  {"first_batch_exact": True, "summed_seconds": .5} for lane in geometry]
        preview = {"adapter_sha256": fake_pin(f"adapter-{slot}") if slot else None,
                   "frozen_model_sha256": fake_pin("common frozen model"), "memory": memory, "application_s": 85.}
        prediction = identity | preview | {"logits": per_slot[slot], "timing": timing,
                                          "admission_sha256": admission_pin, "registry_sha256": grade.REGISTRY}
        predictions_pin = grade.write_new(out / "predictions.json", prediction)
        terminal_info = {"predictions_sha256": predictions_pin, "admission_sha256": admission_pin}
        terminal_pin = grade.write_new(out / "terminal.json", identity | terminal_info |
                                       {"native_key_accessed": False, "status": "complete", "rows": n * len(modes)})
        seals.append(preview | terminal_info | {"slot": slot, "model_key": metrics.SLOTS[slot],
                     "terminal_sha256": terminal_pin, "maximum_generated_reference_difference": 0.,
                     "generated_budget_s": projected, "scoring_s_per_mode": dict.fromkeys(modes, 3.)})
    seal_path = root / "prediction-only.safe.json"
    seal_pin = grade.write_new(seal_path, {
        "study": metrics.STUDY, "protocol_sha256": grade.PROTOCOL, "stage_sha256": stage,
        "reader_receipt_sha256": receipt_pin, "registry_sha256": grade.REGISTRY,
        "wire_sha256": receipt["wire_sha256"], "questions": n, "seven_frozen_readers_complete": True,
        "all_terminals_admitted_before_numeric_results": True, "author_labels_accessed_or_exported": False,
        "per_item_results_exported": False, "readers": seals,
    })
    args = argparse.Namespace(stage_sha256=stage, receipt_sha256=receipt_pin, seal_sha256=seal_pin,
                              custody_sha256=custody_pin, source_receipt_sha256=source_pin,
                              results=results, reader_receipt=receipt_path, seal=seal_path, source=source_path,
                              custody=custody_path, grade_key=key_path)
    return args, key_rows, per_slot, geometry, commit


def exact_oracle(data, key):
    def rank(x):
        ranked = sorted(enumerate(x), key=lambda pair: (-pair[1], pair[0]))
        return {pos for pos, _ in ranked[:2]}, ranked[1][1] == ranked[2][1]

    view_order = ("full-native", "full-mirror", "hide-native", "hide-mirror", "full-pooled", "hide-pooled")
    result = []
    for model, rows in enumerate(data):
        output = {}
        for key_row in key:
            ordinal = key_row["ordinal"]
            parts = [r["logits"] for r in rows if r["ordinal"] == ordinal]
            c = [parts[0], [parts[1][i] for i in MIRROR], parts[2], [parts[3][i] for i in MIRROR]]
            c.extend([[Fraction(a + b, 2) for a, b in zip(c[j], c[j+1])] for j in (0, 2)])
            for name, candidate_scores in zip(view_order, c):
                found, tie = rank(candidate_scores)
                gold = set(key_row["gold"])
                available = {i: r for i, r in enumerate(key_row["negative_rules"]) if r is not None}
                report = output.setdefault(name, {"correct": 0, "hits": 0, "ties": 0,
                                                  "bad": Counter(), "total": Counter(), "by_case": []})
                report["correct"] += found == gold
                report["hits"] += len(found & gold)
                report["ties"] += tie
                report["by_case"].append(found == gold)
                report["bad"].update(available[i] for i in found - gold)
                report["total"].update(available.values())
        result.append(output)
    return result


def rejects(call, code):
    try:
        call()
    except ValueError as exc:
        assert str(exc) == code, (code, str(exc))
    else:
        raise AssertionError(f"did not reject {code}")


def independent_component_fixture():
    # Distinguishes whole-component weighted denominator from mean of components.
    rows = np.array([[1., 0.], [1., 0.], [1., 1.], [0., 1.]])
    groups = ["A", "A", "A", "B"]
    num, weight = metrics.accumulation(rows, groups)
    assert weight.tolist() == [3, 1] and num.tolist() == [[3, 1], [0, 1]]
    actual = metrics.summaries_for_resamples(num, weight, draws=DRAW_COUNT)
    cases = {(1., 1 / 3), (.75, .5), (0., 1.)}
    assert set(map(tuple, actual)) == cases
    counts = Counter(map(tuple, actual))
    oracle_rng = np.random.Generator(np.random.PCG64(38917))
    pair_weights = oracle_rng.multinomial(2, [.5, .5], size=DRAW_COUNT)
    assert counts == {case: int(np.count_nonzero(pair_weights[:, 0] == 2 - idx))
                      for idx, case in enumerate(((1., 1 / 3), (.75, .5), (0., 1.)))}


def decision_fixture():
    n = 100
    canvas = {mode: np.zeros((len(metrics.SLOTS), n), dtype=np.bool_) for mode in metrics.VIEWS}
    for kam, _ in metrics.PAIRS[:2]:
        canvas["full-native"][kam, :3] = True
    group_labels = ["complete-source"] * n
    paired, snapshots, _ = metrics.contrasts(canvas, group_labels, draws=32)
    primary = paired["full-native"]
    assert primary["paired_accuracy_difference"] == .02 and primary["at_least_plus_2_points"]
    assert primary["paired_95_interval"] == [.02, .02] and primary["positive_seeds"] == 2
    assert paired["visibility-interaction-native"] == primary
    assert snapshots["native"][metrics.SLOTS[metrics.PAIRS[0][0]]]["paired_95_interval"] == [.03, .03]
    # Same number of net successes but only one favourable seed misses that gate.
    canvas["full-native"][metrics.PAIRS[0][0], :6] = True
    canvas["full-native"][metrics.PAIRS[1][0], :] = False
    paired, _, _ = metrics.contrasts(canvas, group_labels, draws=32)
    assert paired["full-native"]["at_least_plus_2_points"] and paired["full-native"]["lower_above_zero"]
    assert not paired["full-native"]["at_least_two_favorable_seed_pairs"]
    # Exact cancellation leaves zero, including the lower interval endpoint.
    canvas["full-native"][metrics.PAIRS[1][1], :6] = True
    paired, _, _ = metrics.contrasts(canvas, group_labels, draws=32)
    assert paired["full-native"]["paired_95_interval"] == [0., 0.]
    assert not paired["full-native"]["lower_above_zero"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    decision_fixture()
    checks = {"exact_practical_gain_boundary_and_favorable_seed_counts": True}
    with TemporaryDirectory() as scratch:
        env, key, predictions, geometry, commit = fixture_run(Path(scratch))
        outcome = grade.owner_grade(env, n=N, draws=DRAW_COUNT)
        result = outcome["metric_results"]
        oracle = exact_oracle(predictions, key)
        for slot, reader in enumerate(metrics.SLOTS):
            observed = result["models"][reader]
            for mode, truth in oracle[slot].items():
                view = observed["views"][mode]
                assert view["correct"] == truth["correct"] and view["top2_boundary_ties"] == truth["ties"]
                assert view["top2_overlap_f1"] == truth["hits"] / (2*N)
                for rule in range(4):
                    row = view["by_distractor_rule"][str(rule) if rule else "unknown"]
                    assert row["false_selections"] == truth["bad"][rule] and row["native_negative_options"] == truth["total"][rule]
            for tag in ("full", "hide"):
                actual = observed["both_layouts"][tag]["both_canonically_correct"]
                assert actual == sum(a and b for a, b in zip(oracle[slot][tag+"-native"]["by_case"],
                                                            oracle[slot][tag+"-mirror"]["by_case"]))
        checks["rank_canonical_mirror_ties_pool_both_and_distractor_denominators"] = True
        checks["grouped_uncertainty_seeded_variable_denominator"] = True
        independent_component_fixture()

        raw = grade.encode(outcome)
        for marker in (key[0]["component"], key[0]["original_component"], fake_pin("nonce"), fake_pin("adapter-1")):
            assert marker.encode() not in raw
        checks["aggregate_releases_no_key_or_prediction_rows"] = True
        assert result["maximum_source_proxy_component_size"] == 4 and result["source_proxy_components"] == 6
        assert result["questions_with_duplicate_choice_literals"] == 1

        corrupted = deepcopy(predictions[0])
        corrupted[2]["mode"] = corrupted[1]["mode"]
        rejects(lambda: grade.prediction_coordinates(corrupted, geometry, n=N), "invalid_or_repeated_prediction_coordinate")
        corrupted = deepcopy(predictions[0])
        corrupted[0]["gold"] = [0, 2]
        rejects(lambda: grade.prediction_coordinates(corrupted, geometry, n=N), "invalid_or_repeated_prediction_coordinate")
        corrupted = deepcopy(predictions[0])
        corrupted[0]["bucket"] = metrics.WIDTHS[1]
        rejects(lambda: grade.prediction_coordinates(corrupted, geometry, n=N), "prediction_lane_census_changed")
        checks["repeated_mode_wrong_shape_no_gold_and_bucket_counts"] = True

        for change, reason in (
            (lambda p: p[0].update(gold=[0, 0]), "invalid_canonical_TwoBest_gold"),
            (lambda p: p[0].update(gold=[0, True]), "invalid_canonical_TwoBest_gold"),
            (lambda p: p[0].update(negative_rules=[0, 1, None, 2]), "invalid_aligned_negative_rules"),
            (lambda p: p[4].update(original_component=p[0]["original_component"]),
             "original_dialogue_component_not_contained_in_source_proxy"),
            (lambda p: p[1].update(ordinal=0), "invalid_owner_key_coordinate"),
        ):
            work = deepcopy(key)
            change(work)
            rejects(lambda: grade.key_rows_for_grade(commit | {"rows": work}, commit, n=N), reason)
        checks["malformed_owner_key_group_gold_rules_and_ordinal"] = True

        current = grade.read_json
        opened = []
        bad_terminal = env.results / "run-06" / "terminal.json"
        raw_terminal = bad_terminal.read_bytes()
        bad_terminal.write_bytes(raw_terminal[:-1])
        def spy(path, *p, **kw):
            opened.append(path.name)
            return current(path, *p, **kw)
        with patch.object(grade, "read_json", side_effect=spy):
            rejects(lambda: grade.owner_grade(env, n=N, draws=DRAW_COUNT), "owner_input_SHA256_or_byte_count_changed")
        assert opened == ["reader-receipt.json", "prediction-only.safe.json", *(["terminal.json"]*7)]
        bad_terminal.write_bytes(raw_terminal)
        opened.clear()
        with patch.object(grade, "read_json", side_effect=spy):
            assert grade.owner_grade(env, n=N, draws=DRAW_COUNT) == outcome
        assert opened[-3:] == ["source.safe.json", "custody.private.json", "grade-key.private.json"]
        assert all(name not in opened for name in ("blind-wire.json", "test.json"))
        checks["all_terminal_and_prediction_seals_precede_any_key_open"] = True

        env.seal_sha256 = "0" * 64
        rejects(lambda: grade.owner_grade(env, n=N, draws=DRAW_COUNT), "owner_input_SHA256_or_byte_count_changed")
        checks["externally_pinned_prediction_receipt_required"] = True

    report = {"study": metrics.STUDY, "generated_fixture_only": True, "checked": checks,
              "checks_passed": len(checks), "fixture_questions": N, "fixture_models": len(metrics.SLOTS)}
    if args.output:
        grade.write_new(args.output, report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
