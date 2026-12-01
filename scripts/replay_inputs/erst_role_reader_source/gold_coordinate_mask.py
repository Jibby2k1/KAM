"""Replay the private locked reader tile using native author gold DM coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch
import xml.etree.ElementTree as ET

import materialize as base

LOCK = "4313f3fec44735607482b1527a8c2052e0c66b063cc72bffff31763591ac936f"
MARKER_ONLY = {"marker_disposition", "native_marker_document_tokens"}


def configuration():
    return json.loads(base.read_with_sha(Path(__file__).with_name("gold-coordinate-protocol.json"), LOCK))


def author_dm_schema(raw):
    root = ET.fromstring(raw)
    schema = [el.get("subtypes") for el in root.findall("./header/sigtypes/sig") if el.get("type") == "dm"]
    if schema != ["dm"]:
        raise ValueError("unregistered source type/subtype declaration")


def axis_mask(flattened, spans, native_signals):
    if not native_signals:
        return None, [], "no_attached_publisher_dm"
    coords = set()
    for signal in native_signals:
        if (signal.get("type"), signal.get("subtype"), signal.get("status")) != ("dm", "dm", "gold"):
            return None, [], "nonmatching_author_gold_dm_schema"
        field = signal.get("tokens", "")
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", field):
            return None, [], "malformed_native_document_coordinates"
        numbers = [int(value) for value in field.split(",")]
        if numbers != sorted(set(numbers)) or numbers[-1] > len(flattened):
            return None, [], "nonunique_or_out_of_document_coordinates"
        if not all(any(lo <= number <= hi for lo, hi in spans) for number in numbers):
            return None, [], "at_least_one_marker_token_outside_admitted_edus"
        coords.update(numbers)
    return [" ".join("[MASK]" if pos in coords else flattened[pos - 1] for pos in range(lo, hi + 1))
            for lo, hi in spans], sorted(coords), "verified_generic_gold_coordinate_mask"


def replay(source_dir, out, v1, v1_receipt):
    spec = configuration()
    prior = json.loads(base.read_with_sha(v1_receipt, spec["immutable_v1_receipt_sha256"]))
    if prior["exact_marker_mask_reader_rows"] != 0:
        raise ValueError("unexpected prior gate receipt")
    if prior["materializer_sha256"] != spec["v1_materializer_sha256"] or prior["protocol_sha256"] != spec["v1_protocol_sha256"]:
        raise ValueError("prior hashes outside frozen schema and reader boundary")
    base.read_with_sha(Path(base.__file__), spec["v1_materializer_sha256"])
    prior_files = prior["private_files_sha256"]
    for file, sha256 in prior_files.items():
        base.read_with_sha(v1 / file, sha256)

    episode = base.episode

    def checking_schema(audit, rules, item, source_name, raw):
        author_dm_schema(raw)
        return episode(audit, rules, item, source_name, raw)

    with patch.object(base, "episode", checking_schema), patch.object(base, "mask_source_signals", axis_mask):
        result = base.run(source_dir, out)
    if result["private_files_sha256"]["reader-visible.jsonl"] != prior_files["reader-visible.jsonl"]:
        raise ArithmeticError("mask changed original reader inputs")
    fixed = spec["schema_verified_counts_before_contrast"]
    tiles = fixed["same_source_complement_layout_count"]
    if result["marker_disposition_counts"] != {"no_attached_publisher_dm": fixed["no_attached_marker_source_items"],
        "verified_generic_gold_coordinate_mask": fixed["gold_coordinate_source_items"]}:
        raise ArithmeticError("gold marker compatibility source item count drift")
    if result["exact_marker_mask_reader_rows"] != fixed["gold_coordinate_source_items"] * tiles:
        raise ArithmeticError("all verified markers must produce a complete reader tile")

    def load(path):
        return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}

    original = load(out / "reader-visible.jsonl")
    masked = load(out / "reader-marker-masked.jsonl")
    labels_v2 = load(out / "scorer-labels.jsonl")
    labels_v1 = load(v1 / "scorer-labels.jsonl")
    if not (original.keys() == labels_v2.keys() == labels_v1.keys() and masked.keys() <= original.keys()):
        raise ArithmeticError("new mask output invalidated exact matching tile")
    control = []
    for id_, label in labels_v2.items():
        prior_label = labels_v1[id_]
        if {k: v for k, v in label.items() if k not in MARKER_ONLY} != {k: v for k, v in prior_label.items() if k not in MARKER_ONLY}:
            raise ArithmeticError("the locked scorer role or source metadata changed")
        if label["marker_disposition"] == "no_attached_publisher_dm":
            if id_ in masked or label != prior_label or any("[MASK]" in choice for choice in original[id_]["choices"]):
                raise ArithmeticError("no-marker identity row changed")
            control.append(original[id_])
            continue
        if id_ not in masked or original[id_]["question"] != masked[id_]["question"]:
            raise ArithmeticError("an eligible exact mask lacks a matching visible presentation")
        for slot, (before, after) in enumerate(zip(original[id_]["choices"], masked[id_]["choices"], strict=True)):
            native_slot = label["display_layout"][slot]
            lower, upper = label["native_edu_token_intervals"][native_slot]
            a, b = before.split(" "), after.split(" ")
            changed = [lower + i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]
            expected = [t for t in label["native_marker_document_tokens"] if lower <= t <= upper]
            if changed != expected or any(b[i - lower] != "[MASK]" for i in changed):
                raise ArithmeticError("mask differs from exact author document-global gold positions")
    if len(control) != fixed["no_attached_marker_source_items"] * tiles:
        raise ArithmeticError("no-marker identity control is incomplete")
    control_sha = base.write_rows(out, "reader-no-marker-identity.jsonl", control)
    if load(out / "reader-no-marker-identity.jsonl") != {r["id"]: r for r in control}:
        raise ArithmeticError("identity control readback differs from exact visible rows")
    result["private_files_sha256"]["reader-no-marker-identity.jsonl"] = control_sha
    result.update({"protocol": spec["protocol"], "protocol_sha256": LOCK,
                   "immutable_v1_receipt_sha256": spec["immutable_v1_receipt_sha256"],
                   "coordinate_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "identity_control_source_items": len(control) // tiles,
                   "identity_control_reader_rows": len(control),
                   "visible_bytes_equal_and_all_scorer_geometry_matches_v1": True})
    return result


def self_test():
    raw = b'<rst><header><sigtypes><sig type="dm" subtypes="dm"/></sigtypes></header></rst>'
    author_dm_schema(raw)
    tokens = ["This", "works", "because", "facts", "hold", "away"]
    spans = [(1, 2), (3, 5)]
    marker = {"type": "dm", "subtype": "dm", "tokens": "3", "status": "gold"}
    assert axis_mask(tokens, spans, [marker]) == (["This works", "[MASK] facts hold"], [3], "verified_generic_gold_coordinate_mask")
    assert axis_mask(tokens, spans, [dict(marker, tokens="6")])[2] == "at_least_one_marker_token_outside_admitted_edus"
    assert axis_mask(tokens, spans, [dict(marker, tokens="3,3")])[2] == "nonunique_or_out_of_document_coordinates"
    assert axis_mask(tokens, spans, [dict(marker, status="auto")])[2] == "nonmatching_author_gold_dm_schema"
    assert axis_mask(tokens, spans, []) == (None, [], "no_attached_publisher_dm")
    base.fixture()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--v1-private", type=Path)
    parser.add_argument("--v1-receipt", type=Path)
    parser.add_argument("--private-out", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Generated exact gold coordinate, complement, mirroring, and identity fixture passed")
        return
    if not all((args.source, args.v1_private, args.v1_receipt, args.private_out, args.receipt)):
        parser.error("expected archived source, immutable v1 inputs, and distinct private and count outputs")
    receipt = replay(args.source.resolve(), args.private_out, args.v1_private, args.v1_receipt)
    with args.receipt.open("x") as file:
        file.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
