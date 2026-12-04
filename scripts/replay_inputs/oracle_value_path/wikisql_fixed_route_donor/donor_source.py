"""Freeze the original WikiSQL donor eligibility with no worker-side orientation.

Run with Python 3.11+ from the repository layout or with the sibling
wikisql_band_source_specificity source directory on the import path. The
owner command reads the pinned compact layout manifests and key, and the
pinned source-geometry release. It never opens the prompt wire, a model
checkpoint, or an outcome tape. Worker callers first authenticate their
source geometry with source_geometry.load_worker, then join this overlay
in the existing order. Only the fixed 48 development families are valid.
"""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_band_source_specificity"))
import source_geometry as geometry  # noqa: E402


STUDY = "kam-wikisql-fixed-route-donor-eligibility-v1"
PROTOCOL_PIN = "a713c98fbcebe0c0fd32fe270c892f26d462c9109a0f41f8904af14f9079edfd"
GEOMETRY_PIN = "4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e"
SAFE = "donor-eligibility.safe.json"
PRIVATE = "donor-eligibility.private.json"
CASES = 48
WORLDS = ("factual", "changed", "sham")


def owner_directory(path):
    mode = path.lstat()
    geometry.require(stat.S_ISDIR(mode.st_mode) and mode.st_uid == os.geteuid()
                     and stat.S_IMODE(mode.st_mode) & 0o777 == 0o700,
                     "donor eligibility requires a real owner-only directory")


def source_layout(layout_stage, source):
    owner_directory(layout_stage)
    layout = geometry.read_pinned(layout_stage / "short.safe.json", source["strict_layout_sha256"])
    parent = geometry.read_pinned(layout_stage / "layout.safe.json", source["parent_layout_sha256"])
    bindings = {"wire_sha256": "wire_sha256", "key_sha256": "key_sha256",
                "parent_layout_sha256": "parent_layout_sha256", "tokenizer_sha256": "tokenizer_sha256"}
    upstream = ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")
    geometry.require(layout["study"] == geometry.LAYOUT_STUDY and layout["held_groups"] == parent["held_groups"] == CASES
                     and layout["aligned_short_eligible_groups"] == CASES
                     and all(geometry.is_hash(layout[key]) and layout[key] == source[parent_name]
                             for key, parent_name in bindings.items())
                     and all(geometry.is_hash(parent[name]) and parent[name] == layout[name] for name in upstream),
                     "the exact earlier compact layout and ancestry did not reproduce")
    key = geometry.read_pinned(layout_stage / "short.key.private.json", source["key_sha256"], private=True)
    geometry.require(key["study"] == geometry.LAYOUT_STUDY and type(key["rows"]) is list
                     and len(key["rows"]) == CASES, "missing complete owner layout key")
    return key["rows"], parent["width"]


def approved_roles(worlds):
    geometry.require(type(worlds) is list and len(worlds) == 3
                     and {row["role"] for row in worlds} == set(WORLDS),
                     "invalid original development world roster")
    orientation = {row["role"]: row["expected"] for row in worlds}
    geometry.require(all(type(pair) is list and pair in ([0, 1], [1, 0]) and all(type(k) is int for k in pair)
                         for pair in orientation.values())
                     and orientation["changed"] == orientation["factual"][::-1]
                     and orientation["sham"] == orientation["factual"],
                     "invalid original development option orientation")


def evaluate(blind, authority, parent_width):
    """Validate original role geometry and reveal only the membership bit."""
    geometry.require(blind["id"] == authority["id"] and geometry.is_hash(authority["id"])
                     and geometry.is_hash(authority["family"]),
                     "anonymous source case order differs from the original owner key")
    approved_roles(authority["worlds"])
    shape = authority["geometries"]["aligned_short"]
    width, question, receiver = blind["width"], blind["question_start"], blind["receiver"]
    geometry.require(shape["width"] == width and shape["question_start"] == question
                     and shape["query_rows"] == [width - 1] and shape["native_eligible"] is True
                     and 0 < question <= blind["preoption"] < receiver < width < parent_width,
                     "donor geometry does not preserve the original causal reader layout")
    blocks = shape["evidence_blocks"]
    geometry.require(type(blocks) is list and geometry.ascending(blocks) and bool(blocks) and blocks[0] == 0
                     and all(0 <= block * geometry.BLOCK < question for block in blocks),
                     "invalid original source sender blocks")
    expected_anchor = list(geometry.position_span(0, question))
    expected_evidence = [p for block in blocks[1:] for p in geometry.position_span(block, question)]
    geometry.require(blind["anchor"] == expected_anchor and blind["evidence"] == expected_evidence
                     and all(0 < position < receiver for position in expected_anchor + expected_evidence),
                     "the donor layout changed the original anchor or non-anchor position set")
    span = shape["gold_span"]
    geometry.require(type(span) is list and len(span) == 2 and all(type(item) is int for item in span)
                     and 0 < span[0] < span[1] <= question,
                     "the registered exact gold edit span is malformed or noncausal")
    gold = set(range(*span))
    geometry.require(gold.issubset(set(expected_anchor) | set(expected_evidence)),
                     "the authenticated exact gold edit lies outside the original evidence sender")
    return {"id": blind["id"], "eligible": gold.issubset(expected_evidence)}


def compile_overlay(args):
    geometry.require(args.protocol_sha256 == PROTOCOL_PIN and sha256(args.protocol.read_bytes()).hexdigest() == PROTOCOL_PIN,
                     "fixed-route donor prospective protocol pin changed")
    geometry.require(args.geometry_manifest_sha256 == GEOMETRY_PIN,
                     "this donor source overlay is locked to the original specificity geometry")
    owner_directory(args.geometry_stage)
    source, blind_rows = geometry.admit_roster(args.geometry_stage, GEOMETRY_PIN)
    earlier, parent_width = source_layout(args.layout_stage, source)
    geometry.require(len(blind_rows) == len(earlier) == len({row["family"] for row in earlier}) == CASES
                     and type(parent_width) is int,
                     "all and only the original distinct development families are required")
    decisions = [evaluate(blind, key, parent_width) for blind, key in zip(blind_rows, earlier, strict=True)]
    count = sum(row["eligible"] for row in decisions)
    roster = {"study": STUDY, "rows": decisions}
    manifest = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "geometry_manifest_sha256": GEOMETRY_PIN,
                "geometry_roster_sha256": source["roster_sha256"], "original_layout_sha256": source["strict_layout_sha256"],
                "original_owner_key_sha256": source["key_sha256"],
                "source_implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "total_families": CASES, "eligible_families": count, "ineligible_families": CASES - count,
                "source_only": True, "model_evaluated": False, "answer_orientation_exported": False,
                "prompt_tokens_or_edit_spans_exported": False, "held_inputs_opened": False}
    return manifest, roster


def write_release(out, manifest, roster):
    owner_directory(out.parent)
    if out.exists() or out.is_symlink():
        raise FileExistsError("donor eligibility release requires a fresh owner destination")
    with TemporaryDirectory(prefix=".pending-donor-eligibility-", dir=out.parent) as tmp:
        staging = Path(tmp) / "release"
        staging.mkdir(mode=0o700)
        roster_pin = geometry.write(staging / PRIVATE, roster)
        receipt = {**manifest, "eligible_roster_sha256": roster_pin}
        receipt_pin = geometry.write(staging / SAFE, receipt)
        staging.rename(out)
    return receipt, receipt_pin


def load_worker(overlay_stage, overlay_manifest_sha256, geometry_manifest_sha256, geometry_rows):
    """Authenticate the frozen anonymous Boolean rows in the existing case order."""
    owner_directory(overlay_stage)
    geometry.require(geometry_manifest_sha256 == GEOMETRY_PIN, "worker overlay requires the exact specificity geometry")
    receipt = geometry.read_pinned(overlay_stage / SAFE, overlay_manifest_sha256, private=True)
    geometry.require(receipt["study"] == STUDY and receipt["protocol_sha256"] == PROTOCOL_PIN
                     and receipt["geometry_manifest_sha256"] == geometry_manifest_sha256
                     and receipt["original_layout_sha256"] == geometry.LAYOUT_PIN
                     and all(geometry.is_hash(receipt[name]) for name in ("geometry_roster_sha256", "original_owner_key_sha256"))
                     and receipt["source_implementation_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
                     and receipt["total_families"] == CASES
                     and receipt["source_only"] is True and receipt["model_evaluated"] is False
                     and receipt["answer_orientation_exported"] is False
                     and receipt["prompt_tokens_or_edit_spans_exported"] is False and receipt["held_inputs_opened"] is False,
                     "worker eligibility manifest lost the frozen source-only lineage")
    roster = geometry.read_pinned(overlay_stage / PRIVATE, receipt["eligible_roster_sha256"], private=True)
    geometry.require(set(roster) == {"study", "rows"} and roster["study"] == STUDY
                     and type(roster["rows"]) is list and len(roster["rows"]) == len(geometry_rows) == CASES
                     and len({row["id"] for row in geometry_rows}) == CASES,
                     "worker eligibility roster lost the fixed family count")
    for row, case in zip(roster["rows"], geometry_rows, strict=True):
        geometry.require(set(row) == {"id", "eligible"} and row["id"] == case["id"]
                         and geometry.is_hash(row["id"]) and type(row["eligible"]) is bool,
                         "worker eligibility row contains extra data, invalid booleans, or a reordered case")
    count = sum(row["eligible"] for row in roster["rows"])
    geometry.require(count == receipt["eligible_families"] and CASES - count == receipt["ineligible_families"],
                     "worker roster does not reproduce the safe eligibility counts")
    return receipt, roster["rows"]


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("geometry-stage", "layout-stage", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("geometry-manifest", "protocol"):
        parser.add_argument(f"--{key}-sha256", required=True)
    args = parser.parse_args()
    manifest, roster = compile_overlay(args)
    _, pin = write_release(args.out, manifest, roster)
    print(f"Eligible: {manifest['eligible_families']}/{CASES}. Safe receipt SHA-256: {pin}")


if __name__ == "__main__":
    main()
