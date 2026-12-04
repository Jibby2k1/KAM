"""Admit the sealed NOAA transport outcomes and grade with the owner release."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path

from materialize_development import encode, private_directory, write_private
import reader_tokens as base
import reduce_development_reader as owner
import run_transport_reader as worker
import transport_tokens as transport


STUDY = "kam-noaa-western-transport-owner-competence-v1"
RAW_FIELDS = {
    "study", "wire_sha256", "source_pins", "protocol_commit", "protocol_sha256", "model_receipt_sha256",
    "primary_cell", "gpu", "job", "native_width_histograms", "display_token_ids_by_order",
    "semantic_answer_order", "independent_role_opened", "records",
}


def checked_scores(raw, wire, key, wire_sha):
    owner.fields(raw, RAW_FIELDS)
    if (raw["study"] != worker.SCORE_STUDY or raw["wire_sha256"] != wire_sha
            or raw["source_pins"] != wire["pins"] or raw["protocol_commit"] != transport.PROSPECT_COMMIT
            or raw["protocol_sha256"] != transport.PROSPECT_SHA256
            or raw["primary_cell"] != transport.PRIMARY or raw["model_receipt_sha256"] != worker.MODEL_RECEIPT
            or raw["native_width_histograms"] != wire["native_width_histograms"]
            or raw["display_token_ids_by_order"] != wire["display_token_ids_by_order"]
            or raw["semantic_answer_order"] != wire["semantic_answer_order"]
            or raw["independent_role_opened"] is not False
            or not isinstance(raw["job"], str) or not raw["job"].isascii() or not raw["job"].isdigit()
            or not isinstance(raw["gpu"], str) or not raw["gpu"].isprintable() or not 1 <= len(raw["gpu"]) <= 100):
        raise ValueError("the sealed worker tape differs from the registered NOAA transport, wire, or job")
    if not isinstance(raw["records"], list) or len(raw["records"]) != worker.VIEWS:
        raise ValueError("the sealed transport tape must have exactly 112 ordered views")
    if {row["id"] for row in wire["rows"]} != key.keys():
        raise ValueError("the sealed transport wire and owner grade key contain different views")

    by_lane = {lane: defaultdict(dict) for lane in owner.LANES}
    for source, record in zip(wire["rows"], raw["records"], strict=True):
        owner.fields(record, {"id", "margins"})
        if record["id"] != source["id"]:
            raise ValueError("the scored views no longer match the exact worker wire order")
        owner.fields(record["margins"], set(transport.ARMS))
        context, scope, lane, wet = key[record["id"]]
        correct_label = "Yes" if wet else "No"
        if scope in by_lane[lane][context]:
            raise ValueError("a source scope appears twice in the same context")
        oriented = {}
        for arm, pair in record["margins"].items():
            if (type(pair) is not list or len(pair) != worker.MIRRORS
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
                raise ValueError("all eight transport arms require two finite raw mirror margins")
            # Both serialized vocabularies already use displayed second minus
            # first. The source label is independent of that option order.
            oriented[arm] = tuple(value if displayed[1] == correct_label else -value
                                  for value, displayed in zip(pair, transport.SEMANTIC_ORDERS, strict=True))
        by_lane[lane][context][scope] = {"raw": record["margins"], "oriented": oriented}
    return by_lane


def counts(correct, total):
    return {"correct": correct, "total": total, "accuracy": correct / total}


def scope_summary(pairs):
    correct = [sum(pair[i] > 0 for pair in pairs) for i in range(worker.MIRRORS)]
    both = sum(all(value > 0 for value in pair) for pair in pairs)
    return {
        "queries": len(pairs), "strict_both_order_queries": counts(both, len(pairs)),
        "pooled_presentations": counts(sum(correct), len(pairs) * worker.MIRRORS),
        "per_order": [counts(correct_at_order, len(pairs)) for correct_at_order in correct],
        "tied_presentations": sum(value == 0 for pair in pairs for value in pair),
    }


def preference(pairs, vocabulary):
    if vocabulary == "letter":
        display = (base.OPTIONS,) * worker.MIRRORS
    elif vocabulary == "literal":
        display = transport.SEMANTIC_ORDERS
    else:
        raise ValueError("unexpected response vocabulary")
    token_count = Counter({token: 0 for token in display[0]})
    answer_count = Counter({label: 0 for label in transport.SEMANTIC_ORDERS[0]})
    per_order = [Counter({"first": 0, "second": 0, "tie": 0}) for _ in range(worker.MIRRORS)]
    for pair in pairs:
        for order, value in enumerate(pair):
            if value == 0:
                per_order[order]["tie"] += 1
                continue
            choice = int(value > 0)
            per_order[order][("first", "second")[choice]] += 1
            token_count[display[order][choice]] += 1
            answer_count[transport.SEMANTIC_ORDERS[order][choice]] += 1
    return {
        "vocabulary": vocabulary, "presentations": len(pairs) * worker.MIRRORS,
        "response_token_choices": dict(token_count), "semantic_answer_choices": dict(answer_count),
        "ties": sum(order["tie"] for order in per_order),
        "per_order": [
            {"displayed_tokens": display[i], "semantic_answer_order": transport.SEMANTIC_ORDERS[i],
             "first": row["first"], "second": row["second"], "tied": row["tie"], "presentations": len(pairs)}
            for i, row in enumerate(per_order)
        ],
    }


def summarize_lane(contexts, lane_index):
    scopes = sorted(base.ALL_SCOPES)
    if len(contexts) != owner.CONTEXTS_PER_LANE or any(set(row) != base.ALL_SCOPES for row in contexts.values()):
        raise ValueError("the owner reduction lost a context or one of the four scope slots")
    cells = {}
    for cell in transport.CELLS:
        oriented = {
            context: {slot: {control: entry["oriented"][f"{cell}.{control}"] for control in base.ARMS}
                      for slot, entry in views.items()}
            for context, views in contexts.items()
        }
        summary = owner.summarize_lane(oriented, lane_index)
        for control, result in summary["controls"].items():
            arm = f"{cell}.{control}"
            _, vocabulary, _ = transport.ARMS[arm]
            result["by_scope"] = {
                f"station_{station}_date_{day}": scope_summary([
                    row[station, day]["oriented"][arm] for row in contexts.values()
                ]) for station, day in scopes
            }
            result["observed_choice_preference"] = preference(
                [row[scope]["raw"][arm] for row in contexts.values() for scope in scopes], vocabulary)
        cells[cell] = summary
    return {"contexts": len(contexts), "individual_queries": len(contexts) * len(scopes), "cells": cells}


def reduce(raw, wire, grade, evidence, requests, wire_sha):
    worker.validate_wire(wire)
    key = owner.typed_key(grade, evidence, requests)
    sources = checked_scores(raw, wire, key, wire_sha)
    cohorts = {lane: summarize_lane(sources[lane], i) for i, lane in enumerate(owner.LANES)}
    primary = cohorts["diagnostic"]["cells"][transport.PRIMARY]["controls"]
    pooled = primary["full"]["pooled_presentations"]
    criteria = {
        "target_only_strict_at_least_12_of_14": primary["target_only"]["strict_contexts"]["correct"] >= 12,
        "full_strict_at_least_10_of_14": primary["full"]["strict_contexts"]["correct"] >= 10,
        "full_pooled_at_least_90_percent": 10 * pooled["correct"] >= 9 * pooled["total"],
    }
    return {
        "decision": "competence_pass" if all(criteria.values()) else "competence_stop",
        "primary_cell": transport.PRIMARY, "primary_lane": "diagnostic", "criteria": criteria,
        "descriptive_cells": [cell for cell in transport.CELLS if cell != transport.PRIMARY],
        "typed_endpoint_and_evidence_scope_agreement": {"correct": len(key), "total": worker.VIEWS},
        "cohorts": cohorts, "independent_role_opened": False,
        "interval_method": {"name": "pointwise percentile bootstrap over complete paired contexts",
                            "draws": owner.BOOTSTRAP_DRAWS, "initial_seed": owner.BOOTSTRAP_SEED,
                            "fixed_fit_and_development_only": True},
    }


def run(args):
    if args.wire_sha256 != worker.WIRE_SHA256:
        raise ValueError("the supplied digest differs from the published sealed transport wire")
    for directory in (args.raw_scores.parent, args.wire.parent, args.release_dir,
                      args.release_dir / "worker", args.release_dir / "custody"):
        private_directory(directory)
    raw = owner.authenticated(args.raw_scores, args.raw_sha256, 4 * 1024 * 1024)
    wire = owner.authenticated(args.wire, args.wire_sha256, 8 * 1024 * 1024)
    worker.validate_wire(wire)
    release = owner.authenticated(args.release_dir / "custody/release.private.json", args.release_sha256, 64 * 1024)
    pins = owner.admit_release(release, args.grade_key_sha256)
    expected = {
        "evidence_sha256": pins["worker/evidence.json"], "requests_sha256": pins["worker/requests.json"],
        "tokenizer_sha256": base.TOKENIZER_PIN, "tokenizer_config_sha256": base.CONFIG_PIN,
        "base_renderer_sha256": transport.BASE_RENDERER_SHA256,
        "transport_renderer_sha256": sha256(Path(transport.__file__).read_bytes()).hexdigest(),
    }
    if expected != wire["pins"]:
        raise ValueError("the frozen transport wire does not bind its owner release, tokenizer and renderers")
    evidence = owner.authenticated(args.release_dir / "worker/evidence.json", expected["evidence_sha256"], 512 * 1024)
    requests = owner.authenticated(args.release_dir / "worker/requests.json", expected["requests_sha256"], 512 * 1024)
    grade = owner.authenticated(args.release_dir / "custody/grade_key.json", pins["custody/grade_key.json"], 512 * 1024)
    outcome = reduce(raw, wire, grade, evidence, requests, args.wire_sha256)
    result = {
        "study": STUDY, "worker_scores_sha256": args.raw_sha256, "wire_sha256": args.wire_sha256,
        "source_release_sha256": args.release_sha256, "source_grade_key_sha256": pins["custody/grade_key.json"],
        "source_pins": wire["pins"], "protocol_commit": transport.PROSPECT_COMMIT,
        "protocol_sha256": transport.PROSPECT_SHA256, "model_receipt_sha256": worker.MODEL_RECEIPT,
        "job": raw["job"], "gpu": raw["gpu"], "native_width_histograms": wire["native_width_histograms"],
        "display_token_ids_by_order": wire["display_token_ids_by_order"],
        "semantic_answer_order": wire["semantic_answer_order"],
    } | outcome
    write_private(args.output, encode(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw-scores", "wire", "release-dir", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("raw-sha256", "wire-sha256", "release-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--grade-key-sha256")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
