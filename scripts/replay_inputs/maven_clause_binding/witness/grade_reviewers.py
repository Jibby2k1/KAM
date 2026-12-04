"""Grade two complete sealed MAVEN reviewer tapes on the owner side."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import witness_common as common
from witness_grammar import START, advance
from review_worker import model_identity

MANIFEST_STUDY = "kam-maven-clause-witness-v1"
CENSUS_CODE_SHA256 = "a49d9d2f072dab691499dcafe6de79ef4b847b9a26cca57a75d45badf910d7b9"
PUBLISHER_TRAIN_SHA256 = "a94f92c6ab509b58a8cab026d1984cf0b7095855a23e01f7e7d9c804e39a4761"
LINEAGE = {"protocol_sha256", "capacity_sha256", "census_sha256", "sealer_sha256", "train_sha256", "history_sha256",
           "source_lock_sha256", "development_roster_sha256"}


def admit_packet(root, manifest_path, manifest_sha):
    manifest = common.parse(common.read_private(manifest_path, manifest_sha))
    fields = {"study", "phase", "lineage", "cases", "cases_by_geometry", "anchors_per_case", "option_orders_per_anchor",
              "reviewer_views", "reviewer_wire_sha256", "owner_key_sha256", "source_marker_collision_cases",
              "mirror_unmarked_projection_exact", "public_rows_exported", "model_run", "held_rows_opened"}
    common.need(set(manifest) == fields and manifest["study"] == MANIFEST_STUDY
                and manifest["phase"] == "sealed-development-model-assisted-witness-packets"
                and manifest["cases"] == common.FAMILIES and manifest["anchors_per_case"] == 2
                and manifest["cases_by_geometry"] == {"hard": 12, "other": 12}
                and manifest["option_orders_per_anchor"] == 2 and manifest["mirror_unmarked_projection_exact"] is True
                and manifest["held_rows_opened"] is False and manifest["model_run"] is False
                and manifest["public_rows_exported"] is False and common.pin(manifest["owner_key_sha256"]), "invalid-packet-authority")
    lineage = manifest["lineage"]
    common.need(set(lineage) == LINEAGE and all(common.pin(value) for value in lineage.values())
                and lineage["protocol_sha256"] == common.PROTOCOL and lineage["capacity_sha256"] == common.SOURCE
                and lineage["census_sha256"] == CENSUS_CODE_SHA256 and lineage["train_sha256"] == PUBLISHER_TRAIN_SHA256,
                "invalid-packet-lineage")
    pins = manifest["reviewer_wire_sha256"]
    common.need(set(pins) == set(common.REVIEWERS) and len(set(pins.values())) == 2, "invalid-reviewer-wire-pins")
    wires = {}
    for reviewer in common.REVIEWERS:
        wire_path = root / f"reviewer-{reviewer}" / "wire.private.json"
        rows = common.wire_rows(common.read_private(wire_path, pins[reviewer]))
        wires[reviewer] = {row["request_id"]: row for row in rows}
    common.need(set(wires["llama"]).isdisjoint(wires["smol"]), "overlapping-reviewer-request-ids")
    return manifest, wires


def review_receipt(reviewer, directory, safe_sha, wire_sha):
    safe = common.parse(common.read_private(directory / "reviewer.safe.json", safe_sha))
    common.need(safe["study"] == common.REVIEW and safe["protocol_sha256"] == common.PROTOCOL and safe["reviewer"] == reviewer
                and safe["wire_sha256"] == wire_sha and safe["model"] == model_identity(reviewer)
                and safe["checkpoint_full_bytes_verified"] is True and safe["deterministic_greedy"] is True
                and safe["owner_key_opened"] is False and safe["reviewer_rows"] == common.ROWS
                and common.pin(safe["predictions_sha256"]) and common.pin(safe["reviewer_preflight_sha256"])
                and safe["prompt_definition_sha256"] == common.digest(common.TASK.encode())
                and safe["input_cap"] == common.INPUT_CAP and safe["output_cap"] == common.OUTPUT_CAP,
                "invalid-blind-reviewer-receipt")
    return safe


def read_predictions(reviewer, directory, safe, wire):
    tape = common.parse(common.read_private(directory / "predictions.private.json", safe["predictions_sha256"]))
    common.need(set(tape) == {"study", "reviewer", "protocol_sha256", "wire_sha256", "reviewer_preflight_sha256", "records"}
                and all(tape[key] == safe[key] for key in ("study", "reviewer", "protocol_sha256", "wire_sha256", "reviewer_preflight_sha256"))
                and type(tape["records"]) is list and len(tape["records"]) == common.ROWS,
                "invalid-raw-reviewer-roster")
    by_id = {}
    for item in tape["records"]:
        common.need(set(item) == {"request_id", "status", "completion", "untruncated_input_tokens", "generated_tokens"}
                    and item["request_id"] in wire and item["request_id"] not in by_id and item["status"] in common.STATES,
                    "invalid-private-reviewer-row")
        status, n, generated = (item[key] for key in ("status", "untruncated_input_tokens", "generated_tokens"))
        article = wire[item["request_id"]]["article"].encode()
        collision = common.OPEN in article or common.CLOSE in article
        common.need(type(n) is int and n >= 0 and type(generated) is int and 0 <= generated <= common.OUTPUT_CAP
                    and collision == (status == "reserved_marker"), "invalid-private-reviewer-token-metadata")
        if status == "generated":
            common.need(0 < n <= common.INPUT_CAP and generated > 0 and type(item["completion"]) is str, "invalid-generated-metadata")
        else:
            common.need(item["completion"] is None and ((status == "input_over_cap" and n > common.INPUT_CAP and generated == 0)
                        or (status == "reserved_marker" and n == generated == 0)
                        or (status == "output_limit" and 0 < n <= common.INPUT_CAP and generated == common.OUTPUT_CAP)
                        or (status == "invalid_utf8" and 0 < n <= common.INPUT_CAP and generated > 0)), "invalid-missing-metadata")
        by_id[item["request_id"]] = item
    common.need(set(by_id) == set(wire) and dict(Counter(row["status"] for row in by_id.values())) == safe["status_counts"],
                "reviewer-records-disagree-with-safe-receipt")
    return by_id


def locations(article, quote):
    spans = []
    start = 0
    while (position := article.find(quote, start)) >= 0:
        spans.append((position, position + len(quote)))
        if len(spans) == 2:
            break
        start = position + 1
    return spans


def quote_status(article, value, gold, competitor):
    if not value:
        return "missing"
    try:
        quote = value.encode("utf-8")
    except UnicodeEncodeError:
        return "not_verbatim"
    if len(quote) > common.QUOTE_CAP:
        return "quote_length"
    spans = locations(article, quote)
    if len(spans) != 1:
        return "ambiguous_occurrence" if spans else "not_verbatim"
    lo, hi = spans[0]
    gold_hits = {tuple(pair) for pair in gold if lo <= pair[0] and pair[1] <= hi}
    other_hits = {tuple(pair) for pair in competitor if lo <= pair[0] and pair[1] <= hi}
    if not gold_hits:
        return "wrong_span"
    if len(gold_hits) != 1 or other_hits:
        return "ambiguous_support"
    return "valid"


def grade_view(article, row, expected, trigger, other_trigger, entity_spans, other_entity_spans):
    status = row["status"]
    if status != "generated":
        return {"disposition": status, "correct": False, "valid_witness": False, "trigger": None, "entity": None}
    try:
        state = advance(START, row["completion"].encode())
        common.need(state is not None and state[0] == 7, "unregistered-response-language")
        parsed = common.response(row["completion"])
    except (ValueError, TypeError, UnicodeError):
        return {"disposition": "format_failure", "correct": False, "valid_witness": False, "trigger": None, "entity": None}
    if parsed["answer"] == "ABSTAIN":
        return {"disposition": "abstention", "correct": False, "valid_witness": False, "trigger": None, "entity": None}
    t = quote_status(article, parsed["trigger"], [trigger], [other_trigger])
    e = quote_status(article, parsed["entity"], entity_spans, other_entity_spans)
    right = parsed["answer"] == "AB"[expected]
    return {"disposition": "answered", "correct": right, "valid_witness": right and t == e == "valid", "trigger": t, "entity": e}


def assemble_cases(owner, manifest, wires):
    common.need(owner["study"] == common.OWNER and owner["lineage"] == manifest["lineage"]
                and type(owner["cases"]) is list and len(owner["cases"]) == common.FAMILIES,
                "invalid-owner-key-envelope")
    seen_cases, component_docs, ids = set(), set(), {reviewer: set() for reviewer in common.REVIEWERS}
    cases = []
    for case in owner["cases"]:
        case_id = case["case_id"]
        common.need(type(case_id) is str and case_id not in seen_cases and type(case["hard_geometry"]) is bool
                    and len(case["anchors"]) == len(case["entities"]) == 2 and len(case["views"]) == 8,
                    "invalid-owner-case")
        component = case["component_document_ids"]
        common.need(type(component) is list and all(type(value) is str for value in component)
                    and len(component) == len(set(component)) and case["source_document_id"] in component
                    and component_docs.isdisjoint(component), "overlapping-source-components")
        component_docs.update(component)
        seen_cases.add(case_id)
        views = {}
        ordered = {reviewer: {} for reviewer in common.REVIEWERS}
        role_question = None
        for view in case["views"]:
            reviewer, request_id, anchor, mirror, expected = (view[k] for k in
                ("reviewer", "request_id", "anchor_index", "mirror", "correct_option_index"))
            key = (reviewer, anchor, mirror)
            common.need(reviewer in common.REVIEWERS and all(type(value) is int and value in (0, 1)
                                                            for value in (anchor, mirror, expected))
                        and request_id in wires[reviewer] and request_id not in ids[reviewer] and key not in views,
                        "invalid-owner-view-mapping")
            row = wires[reviewer][request_id]
            article = row["article"].encode()
            common.need(common.digest(article) == case["article_sha256"] and row["anchor"] == case["anchors"][anchor]
                        and row["options"][expected] == case["entities"][anchor]["surface"]
                        and row["options"][1 - expected] == case["entities"][1 - anchor]["surface"], "owner-wire-alignment")
            if role_question is None:
                role_question = (row["event_type"], row["role"])
            common.need(role_question == (row["event_type"], row["role"]), "anchor-visibility-confound")
            marked = common.prompt(row)
            collision = common.OPEN in article or common.CLOSE in article
            common.need(collision == case["literal_marker_collision"] and (marked is None) == collision, "owner-marker-collision")
            a, b = (common.span(item, article) for item in case["anchors"])
            common.need(a != b and article[a[0]:a[1]] == article[b[0]:b[1]], "owner-trigger-byte-pair")
            for entity in case["entities"]:
                common.need(type(entity["mention_extents"]) is list and bool(entity["mention_extents"]), "owner-empty-entity-spans")
                for entity_span in entity["mention_extents"]:
                    common.span(entity_span, article)
            base = common.prompt(row, marked=False)
            order = tuple(row["options"])
            common.need(order not in ordered[reviewer] or ordered[reviewer][order] == base, "unmarked-views-differ-within-order")
            ordered[reviewer][order] = base
            views[key] = (row, expected)
            ids[reviewer].add(request_id)
        for reviewer in common.REVIEWERS:
            for anchor in (0, 1):
                first, alt = (views[(reviewer, anchor, mirror)] for mirror in (0, 1))
                common.need(first[0]["options"] == alt[0]["options"][::-1] and first[1] == 1 - alt[1], "owner-option-mirror")
        cases.append((case, views))
    hard = sum(case["hard_geometry"] for case, _ in cases)
    common.need(hard == common.FAMILIES // 2 and all(ids[name] == set(wires[name]) for name in common.REVIEWERS),
                "invalid-owner-stratum-or-completeness")
    common.need(sum(case["literal_marker_collision"] for case, _ in cases) == manifest["source_marker_collision_cases"],
                "owner-marker-collision-count-mismatch")
    return cases


def summarise(cases, predictions):
    review = {key: {scope: Counter() for scope in ("total", "hard", "other")} for key in common.REVIEWERS}
    overlap = {scope: Counter() for scope in ("total", "hard", "other")}
    for case, views in cases:
        grade_by_model = {}
        subset = "hard" if case["hard_geometry"] else "other"
        for reviewer in common.REVIEWERS:
            grades = []
            for i in (0, 1):
                for mirror in (0, 1):
                    wire, answer = views[(reviewer, i, mirror)]
                    grade = grade_view(wire["article"].encode(), predictions[reviewer][wire["request_id"]], answer,
                                       case["anchors"][i], case["anchors"][1 - i], case["entities"][i]["mention_extents"],
                                       case["entities"][1 - i]["mention_extents"])
                    grades.append(grade)
            grade_by_model[reviewer] = all(row["valid_witness"] for row in grades)
            for scope in ("total", subset):
                tally = review[reviewer][scope]
                tally["families"] += 1
                tally["views"] += len(grades)
                tally["all_option_views_correct_families"] += all(row["correct"] for row in grades)
                tally["strict_witness_families"] += grade_by_model[reviewer]
                tally["correct_option_views"] += sum(row["correct"] for row in grades)
                tally["strict_witness_views"] += sum(row["valid_witness"] for row in grades)
                for row in grades:
                    tally["disposition_" + row["disposition"]] += 1
                    for part in ("trigger", "entity"):
                        if row[part] is not None:
                            tally[f"{part}_{row[part]}"] += 1
        a, b = (grade_by_model[reviewer] for reviewer in common.REVIEWERS)
        label = "both" if a and b else "llama_only" if a else "smol_only" if b else "neither"
        for scope in ("total", subset):
            overlap[scope][label] += 1
    full, hard = overlap["total"]["both"], overlap["hard"]["both"]
    return {"reviewers": {name: {key: dict(value) for key, value in counters.items()} for name, counters in review.items()},
            "strict_witness_family_overlap": {scope: {key: counts[key] for key in ("both", "llama_only", "smol_only", "neither")}
                                               for scope, counts in overlap.items()},
            "decision": {"pass": full >= 18 and hard >= 8, "corroborated": full, "hard_corroborated": hard,
                         "required_total": 18, "required_hard": 8, "denominator_total": 24, "denominator_hard": 12}}


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("packet-root", "manifest", "llama-review", "smol-review", "output", "protocol"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("manifest-sha256", "llama-safe-sha256", "smol-safe-sha256"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    try:
        common.need(common.digest(args.protocol.read_bytes()) == common.PROTOCOL and not args.output.exists(), "protocol-or-fresh-output")
        manifest, wires = admit_packet(args.packet_root, args.manifest, args.manifest_sha256)
        directories = {"llama": args.llama_review, "smol": args.smol_review}
        pins = {"llama": args.llama_safe_sha256, "smol": args.smol_safe_sha256}
        receipts = {name: review_receipt(name, directories[name], pins[name], manifest["reviewer_wire_sha256"][name])
                    for name in common.REVIEWERS}
        tapes = {name: read_predictions(name, directories[name], receipts[name], wires[name]) for name in common.REVIEWERS}
        # Both independently supplied reviewer receipts and row tapes authenticate before reading owner labels.
        owner = common.parse(common.read_private(args.packet_root / "scorer" / "key.private.json", manifest["owner_key_sha256"]))
        result = summarise(assemble_cases(owner, manifest, wires), tapes)
        result |= {"study": "kam-maven-clause-witness-aggregate-v1", "packet_manifest_sha256": args.manifest_sha256,
                   "protocol_sha256": common.PROTOCOL, "reviewer_receipts_sha256": pins, "cases": common.FAMILIES,
                   "scope": "model-assisted qualification on reused publisher training data; aggregate only"}
        print(common.write_private(args.output, result))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as failure:
        msg = str(failure)
        safe = msg if type(failure) is ValueError and msg and all(c in "abcdefghijklmnopqrstuvwxyz-0123456789" for c in msg) else "owner-grading-technical-stop"
        raise SystemExit(safe) from None


if __name__ == "__main__":
    main()
