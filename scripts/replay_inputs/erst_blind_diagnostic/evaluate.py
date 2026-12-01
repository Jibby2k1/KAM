"""Join independently sealed reader predictions to the fixed private scorekeeper file."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from predict import CHANNELS, EXPECTED, LOCK, digest, pack, pinned, preregistration, protocol

CONTROLS = ("native_earlier_oracle", "native_later_oracle")
METHODS = CHANNELS + CONTROLS
NAMES = ("presentation", "complete_source_tile", "complete_natural_pair")


def index(raw, expected_count):
    rows = [json.loads(line) for line in raw.splitlines()]
    indexed = {row["id"]: row for row in rows}
    if len(rows) != expected_count or len(indexed) != expected_count:
        raise ArithmeticError("private score or label presentation count mismatch")
    return indexed


def load_predictions(folder, seal_sha, pre, config):
    committed = pinned(folder / "manifest.json", seal_sha)
    manifest = json.loads(committed)
    if (manifest["protocol_sha256"] != LOCK or manifest["preregistration_sha256"] != digest(pre.read_bytes())
            or manifest["label_accessed"] or set(manifest["raw_score_files"]) != set(EXPECTED)):
        raise ValueError("prediction manifest fails pre-label seal checks")
    full = {}
    for name, requirements in manifest["raw_score_files"].items():
        if requirements["row_count"] != EXPECTED[name] or requirements["source_input_sha256"] != config["input_digests"][name]:
            raise ValueError("score record source commitment mismatch")
        row_file = pinned(folder / f"scores-{name}.jsonl", requirements["private_prediction_sha256"])
        full[name] = index(row_file, EXPECTED[name])
        for item in full[name].values():
            if set(item) != {"id", *CHANNELS} or any(item[key] not in (0, 1, None) for key in CHANNELS):
                raise ValueError("blind prediction has unexpected instrumentation or slot")
    if full["masked"].keys() & full["identity"].keys() or full["masked"].keys() | full["identity"].keys() != full["visible"].keys():
        raise ValueError("known marker and no-marker groups do not tile the visible source")
    for key, row in full["identity"].items():
        if row != full["visible"][key]:
            raise ValueError("blind scorer changed despite byte-identical reader row")
    return full, manifest


def target_from_native_control(label, choose_earlier):
    earlier_role = int(label["native_edu_ids"][1] < label["native_edu_ids"][0])
    canonical_role = earlier_role if choose_earlier else 1 - earlier_role
    role = canonical_role if label["asked_role_index"] == 0 else 1 - canonical_role
    return label["display_layout"].index(role)


def groups(labels, selected):
    by_item = defaultdict(list)
    item_labels = {}
    for row_id in sorted(selected):
        row = labels[row_id]
        by_item[row["item_key"]].append(row_id)
        prior = item_labels.setdefault(row["item_key"], row)
        if any(prior[k] != row[k] for k in ("relation", "genre", "pair_key", "source_object", "native_role_first")):
            raise ArithmeticError("one source tile has conflicting original metadata")
    for members in by_item.values():
        cells = {(labels[key]["asked_role_index"], tuple(labels[key]["display_layout"])) for key in members}
        if len(members) != 4 or cells != {(0, (0, 1)), (0, (1, 0)), (1, (0, 1)), (1, (1, 0))}:
            raise ArithmeticError("presentations did not cover both roles and both layouts")
    pair_roster = defaultdict(list)
    for item, label in item_labels.items():
        pair_roster[label["pair_key"]].append(item)
    complete = {}
    for pair, members in pair_roster.items():
        if len(members) == 1:
            continue
        if len(members) != 2:
            raise ArithmeticError("a protected natural-order pair has extra native examples")
        before, after = (item_labels[item] for item in members)
        if (before["native_role_first"] == after["native_role_first"] or before["source_object"] == after["source_object"]
                or (before["relation"], before["genre"]) != (after["relation"], after["genre"])):
            raise ArithmeticError("complete pair lost document or native-order match")
        complete[pair] = tuple(sorted(by_item[members[0]] + by_item[members[1]]))
    return {"presentation": {row_id: (row_id,) for row_id in sorted(selected)},
            "complete_source_tile": dict(by_item), "complete_natural_pair": complete}


def selection_for_method(predictions, labels, method):
    if method in CHANNELS:
        return {row_id: values[method] for row_id, values in predictions.items()}
    return {row_id: target_from_native_control(labels[row_id], method == CONTROLS[0]) for row_id in predictions}


def indicators(rows, group, score_labels):
    output = {}
    for key, members in group.items():
        covered = all(rows[item] is not None for item in members)
        correct = all(rows[item] == score_labels[item]["target_slot"] for item in members)
        output[key] = (covered, correct)
    return output


def fraction(num, den):
    return num / den if den else None


def summarize_outcomes(outcomes):
    covered = sum(cover for cover, _ in outcomes.values())
    correct = sum(right for _, right in outcomes.values())
    count = len(outcomes)
    return {"denominator": count, "covered": covered, "abstained": count - covered, "correct": correct,
            "accuracy": fraction(correct, count), "coverage": fraction(covered, count),
            "accuracy_given_coverage": fraction(correct, covered)}


def score_cohort(predictions, labels, config):
    report = {}
    for scope in ("all", *config["questions_and_canonical_roles"]):
        keys = {key for key in predictions if scope == "all" or labels[key]["relation"] == scope}
        hierarchy = groups(labels, keys)
        report[scope] = {}
        for method in METHODS:
            out = selection_for_method(predictions, labels, method)
            report[scope][method] = {name: summarize_outcomes(indicators(out, group, labels))
                                      for name, group in hierarchy.items()}
    return report


def change_bins(before, after, index):
    raw = Counter((before[key][index], after[key][index]) for key in before)
    return {"both": raw[True, True], "lost": raw[True, False], "gained": raw[False, True],
            "neither": raw[False, False], "mean_delta": fraction(raw[False, True] - raw[True, False], len(before))}


def matched_changes(visible, after, labels, config):
    result = {}
    for scope in ("all", *config["questions_and_canonical_roles"]):
        keys = {key for key in after if scope == "all" or labels[key]["relation"] == scope}
        hierarchy = groups(labels, keys)
        result[scope] = {}
        for method in METHODS:
            before = selection_for_method({key: visible[key] for key in keys}, labels, method)
            treated = selection_for_method({key: after[key] for key in keys}, labels, method)
            report = {}
            for name, groups_ in hierarchy.items():
                pre = indicators(before, groups_, labels)
                post = indicators(treated, groups_, labels)
                report[name] = {"before": summarize_outcomes(pre), "after": summarize_outcomes(post),
                                "accuracy_change": change_bins(pre, post, 1), "coverage_change": change_bins(pre, post, 0)}
            result[scope][method] = report
    complete = groups(labels, set(after))["complete_natural_pair"]
    ten_sources = {key for rows in complete.values() for key in rows}
    return result, ten_sources


def check_labels(labels, predictions):
    if labels.keys() != predictions["visible"].keys():
        raise ValueError("sealed scorer labels do not match the frozen literal reader IDs")
    for item in labels.values():
        if item["target_slot"] != item["display_layout"].index(item["asked_role_index"]):
            raise ValueError("gold role does not match its sealed slot mapping")
    for name, expected in (("visible", (24, 12)), ("masked", (17, 5)), ("identity", (7, 0))):
        group = groups(labels, set(predictions[name]))
        if (len(group["complete_source_tile"]), len(group["complete_natural_pair"])) != expected:
            raise ValueError("immutable pairing boundary violated")


def evaluate(sealed, seal_sha, labels_path, pre_path, out_path):
    config = protocol()
    preregistration(pre_path)
    scores, manifest = load_predictions(sealed, seal_sha, pre_path, config)
    # This is the first and only scorekeeper label read, after exact blind seal verification.
    labels = index(pinned(labels_path, config["held_scorer_labels_digest"]), EXPECTED["visible"])
    check_labels(labels, scores)
    reports = {cohort: score_cohort(predictions, labels, config) for cohort, predictions in scores.items()}
    paired, complete_tile_keys = matched_changes(scores["visible"], scores["masked"], labels, config)
    paired_complete, _ = matched_changes(scores["visible"], {key: scores["masked"][key] for key in complete_tile_keys}, labels, config)
    identity, _ = matched_changes(scores["visible"], scores["identity"], labels, config)
    aggregate = {"protocol": config["protocol"], "protocol_sha256": LOCK,
                 "frozen_reader_receipt_sha256": config["source_reader_receipt_sha256"],
                 "frozen_lexical_subtype_gate_sha256": config["source_lexical_subtype_miss_sha256"],
                 "preregistration_sha256": digest(pre_path.read_bytes()), "blind_prediction_manifest_sha256": seal_sha,
                 "blind_prediction_sha256_by_view": {key: data["private_prediction_sha256"]
                                                       for key, data in manifest["raw_score_files"].items()},
                 "scoring_results": reports, "mask_minus_visible_same_17_sources": paired,
                 "mask_minus_visible_five_complete_pair_subset": paired_complete,
                 "seven_no_marker_identity_invariant": identity,
                 "native_order_controls_use_scorer_side_offsets": True,
                 "data_reuse_scope": "Publisher-training, archived 24 source items only. All inference descriptive and local.",
                 "model_trained_or_tested": False}
    with out_path.open("x") as out:
        out.write(json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def fixture():
    archived = {}
    predictions = {}
    for source in (0, 1):
        for role in (0, 1):
            for layout in ((0, 1), (1, 0)):
                key = "".join(map(str, (source, role, *layout)))
                label = {"id": key, "item_key": str(source), "relation": "cause", "pair_key": "test",
                         "genre": "fixture", "source_object": str(source), "native_role_first": source == 0,
                         "native_edu_ids": (2, 3) if source == 0 else (3, 2), "display_layout": layout,
                         "asked_role_index": role, "target_slot": layout.index(role)}
                archived[key] = label
                predictions[key] = label["target_slot"]
    group = groups(archived, set(predictions))
    assert summarize_outcomes(indicators(predictions, group["complete_natural_pair"], archived))["correct"] == 1
    first = next(iter(predictions))
    predictions[first] = None
    result = summarize_outcomes(indicators(predictions, group["complete_natural_pair"], archived))
    assert (result["abstained"], result["correct"], result["coverage"]) == (1, 0, 0)
    oracle = {item: target_from_native_control(val, True) for item, val in archived.items()}
    assert summarize_outcomes(indicators(oracle, group["complete_source_tile"], archived))["correct"] == 1
    assert summarize_outcomes(indicators(oracle, group["complete_natural_pair"], archived))["correct"] == 0
    assert change_bins({"a": (True, True)}, {"a": (False, False)}, 1)["mean_delta"] == -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--sealed-sha256")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Generated complete-pair, abstention, native orientation, and paired-change fixtures passed")
        return
    if not all((args.sealed, args.sealed_sha256, args.labels, args.preregistration, args.out)):
        parser.error("expected sealed score files and a distinct private scorekeeper label file")
    evaluate(args.sealed, args.sealed_sha256, args.labels, args.preregistration, args.out)


if __name__ == "__main__":
    main()
