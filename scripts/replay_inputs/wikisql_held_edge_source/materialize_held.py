"""Reproduce the fixed WikiSQL source roster and release a sealed owner handoff."""

from argparse import ArgumentParser
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import qualify_held as frozen


STUDY = "kam-wikisql-publisher-test-edge-handoff-v1"
CAPACITY_SHA256 = "cbd2ee08522175752cf5553828ab1e0c6b529ae4b2a5330287bea8ebe840a282"
WORKER_WIRE = "aligned-token-wire.private.json"
WORKER_GEOMETRY = "edge-geometry.private.json"
OWNER_ORIENTATION = "world-orientation.private.json"
MANIFEST = "handoff.safe.json"


def admit_capacity(path):
    frozen.require_pin(path, CAPACITY_SHA256)
    receipt = json.loads(path.read_bytes())
    if (receipt["study"] != frozen.STUDY or receipt["status"] != "source-capacity-pass"
            or receipt["qualified_independent_components"] != frozen.REQUIRED
            or receipt["required_independent_components"] != frozen.REQUIRED
            or receipt["model_evaluated"] or receipt["private_candidate_rows_or_roles_written"]):
        raise ValueError("the receipt did not authorize the exact source-only eligibility roster")
    code_paths = (Path(frozen.__file__), frozen.FALLBACK / "qualify.py", frozen.FALLBACK / "reservations.py",
                  Path(frozen.w.__file__), frozen.FALLBACK / "native_layout.py", frozen.FALLBACK / "short_layout.py",
                  frozen.FALLBACK / "strict_short_layout.py", frozen.CIRCUIT / "preoption_boundary.py",
                  frozen.EDGE / "edge_read.py")
    if {path.name: frozen.file_sha(path) for path in code_paths} != receipt["code_sha256"]:
        raise ValueError("source qualification code changed after the published count")
    return receipt


def accepted_candidates(root, tables, questions, families, tokenizer, order_key):
    captured = []
    original_check = frozen.layout_check

    def capture(candidate, source_tokenizer, atoms):
        profile = original_check(candidate, source_tokenizer, atoms)
        captured.append(candidate)
        return profile

    # The count-only scanner assumes one successful layout per iteration. Tap
    # only its successful validation return and preserve its pinned source.
    with patch.object(frozen, "layout_check", capture):
        metrics, counts = frozen.qualify(root, tables, questions, families, tokenizer, order_key)
    if len(captured) != len(metrics):
        raise ValueError("source replay did not bind each accepted layout exactly once")
    return captured, metrics, counts


def replay_source(args, capacity, tokenizer, order_key):
    prior_file = frozen.FALLBACK / "qualification.safe.json"
    frozen.require_pin(prior_file, capacity["prior_source_receipt_sha256"])
    lock = frozen.load_e641()
    if (lock["publisher_revision"] != capacity["publisher_revision"]
            or lock["archive_sha256"] != capacity["publisher_archive_sha256"]):
        raise ValueError("publisher source archive identity changed")
    prior, reservations = frozen.load_prior(args, frozen.file_sha)
    if reservations != capacity["reservation_receipt"]:
        raise ValueError("historical reservation inventory drifted")
    with TemporaryDirectory(prefix="kam-wikisql-held-edge-private-") as temporary:
        root = Path(temporary)
        transport = frozen.source_members(args.archive, root, lock)
        tables, questions, families, population, matches = frozen.identities(root, lock, prior)
        if (transport != capacity["transport"] or population != capacity["population"]
                or matches != capacity["prior_component_match_reasons"]):
            raise ValueError("source membership or exclusions did not reproduce")
        candidates, metrics, counts = accepted_candidates(root, tables, questions, families, tokenizer, order_key)
    if len(candidates) != frozen.REQUIRED or counts != capacity["selected_search_counts"]:
        raise ValueError("deterministic source eligibility did not reproduce the sealed capacity receipt")
    profile = capacity["candidate_profiles"]
    ranges = {name: [min(row[name] for row in metrics), max(row[name] for row in metrics)] for name in profile["ranges"]}
    totals = {name: sum(row[name] for row in metrics) for name in profile["counts"]}
    if ranges != profile["ranges"] or totals != profile["counts"]:
        raise ValueError("held source profiles did not reproduce the sealed capacity receipt")
    return candidates


def token_handle(order_key, scope, original):
    return hmac.digest(order_key, frozen.w.canonical((STUDY, scope, original)), "sha256").hex()


def render_candidates(candidates, tokenizer, order_key):
    wire_rows, geometry_rows, orientation_rows = [], [], []
    atoms = frozen.filler_atoms(tokenizer)
    for raw_wire, raw_key, _ in candidates:
        parent = {"id": raw_wire["id"], "views": {"native_short": [world["presentations"] for world in raw_wire["worlds"]]}}
        compact_wire, compact_key = frozen.case_layout(raw_wire, raw_key, parent, tokenizer, atoms)
        strict_wire, strict_key, _, _ = frozen.case_variant(
            raw_wire, raw_key, compact_wire, compact_key, tokenizer, atoms)
        layout = strict_key["geometries"]["aligned_short"]
        preoption = frozen.verify_preoption_row(strict_wire, strict_key, tokenizer)
        question, width = layout["question_start"], layout["width"]
        evidence, background = frozen.source_positions(layout["evidence_blocks"], layout["foil_blocks"],
                                                        question, frozen.BLOCK)
        if (not 0 < question < preoption + 1 < width < frozen.WIDTH
                or not set(range(*layout["gold_span"])).issubset(evidence)):
            raise ValueError("strict source placement did not replay at handoff")
        handle = token_handle(order_key, "case", raw_wire["id"])
        wire_rows.append({"id": handle, "presentations": strict_wire["views"]["aligned_short"]})
        geometry_rows.append({"id": handle, "width": width, "question_start": question, "preoption": preoption,
                              "receiver": preoption + 1, "evidence": list(evidence), "background": list(background)})
        orientation_rows.append({"id": handle, "family": token_handle(order_key, "family", raw_key["family"]),
                                 "worlds": strict_key["worlds"]})
    sheets = [{"study": STUDY, "rows": records} for records in (wire_rows, geometry_rows, orientation_rows)]
    worker_cases(*sheets[:2], expected=len(candidates))
    validate_orientation(sheets[2], [row["id"] for row in wire_rows])
    return sheets


def worker_cases(wire, geometry, *, expected=frozen.REQUIRED):
    """Return reader cases with opaque world index and stable option mirror order."""
    if any(sheet["study"] != STUDY or len(sheet["rows"]) != expected for sheet in (wire, geometry)):
        raise ValueError("worker sheets were written for a different run size or protocol")
    cases = []
    seen = set()
    for token_row, positions in zip(wire["rows"], geometry["rows"], strict=True):
        case_id = token_row["id"]
        width = positions["width"]
        question, preoption, receiver = (positions[field] for field in ("question_start", "preoption", "receiver"))
        if (token_row.keys() != {"id", "presentations"} or positions.keys() !=
                {"id", "width", "question_start", "preoption", "receiver", "evidence", "background"}
                or case_id != positions["id"] or case_id in seen or not is_digest(case_id)
                or receiver != preoption + 1 or not 0 < question <= preoption < receiver < width < frozen.WIDTH):
            raise ValueError("invalid held worker case identity, geometry, or schema")
        seen.add(case_id)
        evidence, background = (tuple(positions[field]) for field in ("evidence", "background"))
        for indices in (evidence, background):
            if not indices or tuple(sorted(set(indices))) != indices or not 0 < indices[0] <= indices[-1] < question:
                raise ValueError("invalid held sender rows")
        if len(evidence) != len(background) or set(evidence).intersection(background):
            raise ValueError("held sender sets must be matched and disjoint")
        worlds = token_row["presentations"]
        if len(worlds) != 3 or any(len(pair) != 2 or any(len(ids) != width or ids[0] != 128000
                                                       or any(type(token) is not int or token < 0 for token in ids)
                                                       for ids in pair)
                                  or pair[0][:receiver] != pair[1][:receiver] for pair in worlds):
            raise ValueError("held worker lost aligned mirror geometry")
        cases.append({"id": case_id, "width": width, "evidence": evidence, "background": background,
                      "preoption": preoption, "receiver": receiver, "worlds": worlds})
    return cases


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def validate_orientation(orientation, case_ids):
    if orientation["study"] != STUDY or len(orientation["rows"]) != len(case_ids):
        raise ValueError("owner orientation roster mismatch")
    families = set()
    for owner, case_id in zip(orientation["rows"], case_ids, strict=True):
        if (owner.keys() != {"id", "family", "worlds"} or owner["id"] != case_id or not is_digest(owner["family"])
                or owner["family"] in families or len(owner["worlds"]) != 3
                or any(world.keys() != {"role", "expected"} for world in owner["worlds"])):
            raise ValueError("invalid owner orientation identity, family or roles")
        families.add(owner["family"])
        labels = {world["role"]: world["expected"] for world in owner["worlds"]}
        if (set(labels) != {"factual", "changed", "sham"} or labels["factual"] not in ([0, 1], [1, 0])
                or labels["changed"] != labels["factual"][::-1] or labels["sham"] != labels["factual"]):
            raise ValueError("owner answers do not mirror and change only in the factual edit")


def atomic_release(output_parent, sheets, capacity_sha256, *, expected=frozen.REQUIRED):
    frozen.owner_mode(output_parent, 0o700)
    if any(output_parent.iterdir()):
        raise ValueError("the handoff requires an empty owner directory")
    wire, geometry, orientation = sheets
    cases = worker_cases(wire, geometry, expected=expected)
    validate_orientation(orientation, [case["id"] for case in cases])
    with TemporaryDirectory(prefix=".sealed-", dir=output_parent) as temporary:
        root = Path(temporary)
        worker = root / "worker"
        owner = root / "owner"
        worker.mkdir(mode=0o700)
        owner.mkdir(mode=0o700)
        pins = {WORKER_WIRE: frozen.write(worker / WORKER_WIRE, wire),
                WORKER_GEOMETRY: frozen.write(worker / WORKER_GEOMETRY, geometry),
                OWNER_ORIENTATION: frozen.write(owner / OWNER_ORIENTATION, orientation)}
        manifest = {"study": STUDY, "source_capacity_sha256": capacity_sha256,
                    "materializer_sha256": frozen.file_sha(Path(__file__)), "cases": expected,
                    "files_sha256": pins, "model_executed": False, "worker_contains_answer_orientation": False}
        commitment = frozen.write(root / MANIFEST, manifest)
        root.rename(output_parent / "handoff")
    return commitment


def load_worker(root, manifest_sha256, *, expected=frozen.REQUIRED):
    """Authenticate a staged handoff and read only its outcome-blind sheets."""
    frozen.owner_mode(root, 0o700)
    frozen.owner_mode(root / MANIFEST, 0o600)
    frozen.require_pin(root / MANIFEST, manifest_sha256)
    manifest = json.loads((root / MANIFEST).read_bytes())
    if (manifest["study"] != STUDY or manifest["source_capacity_sha256"] != CAPACITY_SHA256
            or manifest["cases"] != expected or manifest["model_executed"] is not False
            or manifest["worker_contains_answer_orientation"] is not False):
        raise ValueError("unexpected held manifest lineage")
    worker = root / "worker"
    frozen.owner_mode(worker, 0o700)
    sheets = []
    for name in (WORKER_WIRE, WORKER_GEOMETRY):
        path = worker / name
        frozen.owner_mode(path, 0o600)
        frozen.require_pin(path, manifest["files_sha256"][name])
        sheets.append(json.loads(path.read_bytes()))
    return worker_cases(*sheets, expected=expected)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("verified-capacity", "archive", "out", "tokenizer", "reserve-wtq", "reserve-tabfact",
                 "reserve-oracle-parent", "blind-key", "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reserve-tabver", type=Path, action="append", required=True)
    parser.add_argument("--reserve", type=Path, action="append", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    capacity = admit_capacity(args.verified_capacity)
    frozen.owner_mode(args.out, 0o700)
    if any(args.out.iterdir()):
        raise ValueError("the handoff requires an empty owner directory")
    frozen.owner_mode(args.archive, 0o600)
    frozen.owner_mode(args.blind_key, 0o600)
    order_key = args.blind_key.read_bytes()
    if len(order_key) != 32 or sha256(order_key).hexdigest() != capacity["owner_order_key_sha256"]:
        raise ValueError("the owner key does not reproduce the qualified roster")
    frozen.require_pin(args.tokenizer, capacity["tokenizer_sha256"])
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    candidates = replay_source(args, capacity, tokenizer, order_key)
    sheets = render_candidates(candidates, tokenizer, order_key)
    manifest_sha256 = atomic_release(args.out, sheets, CAPACITY_SHA256)
    print(json.dumps({"cases": frozen.REQUIRED, "handoff_sha256": manifest_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
