"""Freeze the 48 development sender groups before reading stock mass or edited outcomes."""

from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import re
import stat
from statistics import mean
import sys


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-band-source-specificity-geometry-v1"
NOMINEE = "9-16"
MANIFEST = "source-geometry.safe.json"
ROSTER = "source-geometry.private.json"
PROTOCOL_PIN = "08af147971d23ec67ed126e1a3e7acd3093af6c5ccb976d9ae5709292738030d"
DEVELOPMENT_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
LAYOUT_PIN = "61faa7d69092addeb73481746c4b0d3ff269a6eeeb1861a1b6f05d3c682d686b"
LAYOUT_STUDY = "kam-wikisql-native-value-path-short-v1"
CASES, WIDTH, BLOCK, CALIPER, LIMIT = 48, 8192, 64, 128, 8
FAILURES = ("empty_nonanchor", "insufficient_pool", "no_caliper_assignment")
ALGORITHM = "increasing equal-count L1; lexicographic token-position ties"
GEOMETRY_KEYS = {"id", "width", "question_start", "preoption", "receiver", "anchor", "evidence",
                 "backgrounds", "match_status"}
SOURCE_CODE_PINS = {
    "wikisql_edge_bundle/edge_bundle.py": "21e277e33435cc152b519d015bb982a938b8ca463548190d5e9a8008676f0084",
    "wikisql_edge_bundle/edge_read.py": "8956fc1c5e8d63f6c432798810d97cbfc55653b2acffed595dbcb53184cd444c",
    "wikisql_fallback/native_short_intervene.py": "c0a9fc626b0c8f6077c564123776680533843f82528071baf822096d3d1cddaa",
    "wikisql_fallback/native_intervene.py": "be4fc85d3de82293b45cc4cbb855681939f4e2097c267939c2e33388b46e45c1",
    "wikisql_circuit_geometry/preoption_patch.py": "069bd6cc1ff9a3b6d28746aa468894696c820b7296cd4059521ad2afed95f9b4",
    "wikisql_circuit_geometry/preoption_boundary.py": "5ffa1a244ceff4453f4fbbb70d34851cc3d244b814ca78d5df45c1098ee4c55b",
    "wikisql_circuit_geometry/donor_order.py": "89bf6c5ba64e2d6e5d69896bc611901401489e156a2d57df25eb5ff4d248c8ea",
    "wikisql_residual_patch/residual_patch.py": "634fd87f33dd000aabf5a390e2d657b027f004a7010f286e816fb010f4a94496",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def owner_path(path, *, directory=False):
    info = path.lstat()
    kind, mode = (stat.S_ISDIR, 0o700) if directory else (stat.S_ISREG, 0o600)
    require(kind(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode,
            "source geometry requires owner-only regular files and directories")


def read_pinned(path, digest, *, private=False):
    if private:
        owner_path(path)
    raw = path.read_bytes()
    require(is_hash(digest) and sha256(raw).hexdigest() == digest, "source geometry commitment mismatch")
    return json.loads(raw)


def write(path, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def ascending(values):
    return all(type(x) is int for x in values) and list(values) == sorted(set(values))


def ranked_backgrounds(evidence, pool, *, caliper=CALIPER, limit=LIMIT):
    """Exact top-k strictly increasing assignments, ordered by L1 cost then tuple."""
    require(ascending(evidence) and ascending(pool) and caliper >= 0 and limit > 0,
            "distance matching requires sorted distinct candidate positions")
    if not evidence or len(pool) < len(evidence):
        return []
    # Entries are (additive cost, increasing tuple) for each evidence prefix.
    # Keeping k is exact because all future choices extend competing prefixes
    # by the same additions, preserving their cost order and lexical tie order.
    best = [[(0, ())]] + [[] for _ in evidence]
    for position in pool:
        first = bisect_left(evidence, position - caliper)
        last = bisect_right(evidence, position + caliper)
        for i in range(last - 1, first - 1, -1):
            if not best[i]:
                continue
            added = abs(evidence[i] - position)
            used = [(cost + added, positions + (position,)) for cost, positions in best[i]]
            # Taking and skipping this last position produce disjoint tuples.
            best[i + 1] = sorted(best[i + 1] + used)[:limit]
    return best[-1]


def position_span(block, question):
    return range(max(1, BLOCK * block), min(question, BLOCK * (block + 1)))


def edits(geometry, question):
    spans = []
    for name in ("gold_span", "sham_span"):
        start, stop = geometry[name]
        require(type(start) is int and type(stop) is int and 0 < start < stop <= question,
                "a source edit crosses the original question boundary")
        spans.append(set(range(start, stop)))
    require(spans[0].isdisjoint(spans[1]), "source edit spans overlap")
    return spans


def build_row(case, geometry):
    question, width, receiver = geometry["question_start"], case["width"], case["receiver"]
    require(all(type(x) is int for x in (question, width, receiver, case["preoption"]))
            and receiver == case["preoption"] + 1 and 0 < question < receiver < width < WIDTH
            and geometry["width"] == width, "registered receiver bounds changed")
    original = case["evidence"]
    blocks, foil_blocks = geometry["evidence_blocks"], geometry["foil_blocks"]
    require(ascending(blocks) and len(foil_blocks) >= 6 and len(set(foil_blocks)) == len(foil_blocks)
            and 0 in blocks and set(foil_blocks).isdisjoint({0, *blocks})
            and all(type(block) is int and 1 <= block < (width - 1) // BLOCK - 1 for block in foil_blocks)
            and tuple(original) == tuple(chain.from_iterable(position_span(block, question) for block in blocks)),
            "registered original sender or foil geometry changed")
    anchor = list(position_span(0, question))
    evidence = [position for position in original if position >= BLOCK]
    require(bool(anchor) and ascending(original) and all(0 < x < question for x in original),
            "the original block-zero sender did not replay")
    gold, sham = edits(geometry, question)
    require(gold.issubset(original), "the gold edit escaped the original evidence sender")
    exclusions = set(original) | gold | sham | {0, *anchor}
    pool = sorted({x for block in foil_blocks for x in position_span(block, question)} - exclusions)
    candidates = ranked_backgrounds(evidence, pool)
    if not evidence:
        status = "empty_nonanchor"
    elif len(pool) < len(evidence):
        status = "insufficient_pool"
    elif not candidates:
        status = "no_caliper_assignment"
    else:
        status = "matched"
    backgrounds = [{"positions": list(positions), "total_distance": cost,
                    "within_64": sum(abs(a - b) <= BLOCK for a, b in zip(evidence, positions, strict=True))}
                   for cost, positions in candidates]
    row = {"id": case["id"], "width": width, "question_start": question, "preoption": case["preoption"],
           "receiver": receiver, "anchor": anchor, "evidence": evidence, "backgrounds": backgrounds, "match_status": status}
    audit = {"available_foil_tokens": len(pool), "nonanchor_overlaps_sham": not sham.isdisjoint(evidence)}
    return row, audit


def validate_row(row):
    require(set(row) == GEOMETRY_KEYS and is_hash(row["id"]), "invalid geometry row schema or identity")
    width, question, preoption, receiver = (row[k] for k in ("width", "question_start", "preoption", "receiver"))
    require(all(type(x) is int for x in (width, question, preoption, receiver))
            and 0 < question < receiver == preoption + 1 < width < WIDTH, "invalid geometry receiver suffix")
    anchor, evidence, candidates = (row[k] for k in ("anchor", "evidence", "backgrounds"))
    status = row["match_status"]
    require(anchor == list(position_span(0, question)) and bool(anchor) and ascending(anchor)
            and ascending(evidence) and all(BLOCK <= x < question for x in evidence),
            "invalid non-anchor evidence or anchor positions")
    require(status in ("matched", *FAILURES) and (status == "matched") == bool(candidates)
            and (status == "empty_nonanchor") == (not evidence) and len(candidates) <= LIMIT,
            "geometry feasibility state and candidate count disagree")
    rank = []
    for background in candidates:
        require(set(background) == {"positions", "total_distance", "within_64"}, "invalid background schema")
        positions = background["positions"]
        require(len(positions) == len(evidence) and ascending(positions)
                and all(BLOCK <= x < question for x in positions) and set(positions).isdisjoint(evidence),
                "background violates size, causality or sender separation")
        distances = [abs(a - b) for a, b in zip(evidence, positions, strict=True)]
        require(distances and max(distances) <= CALIPER and sum(distances) == background["total_distance"]
                and sum(distance <= BLOCK for distance in distances) == background["within_64"],
                "background distance audit changed")
        rank.append((background["total_distance"], tuple(positions)))
    require(rank == sorted(set(rank)), "backgrounds lost unique distance and lexical order")


def admit_roster(geometry_stage, manifest_sha256):
    """Read the committed blind sender roster without opening source tokens or answer roles."""
    manifest = read_pinned(geometry_stage / MANIFEST, manifest_sha256)
    require(manifest.get("study") == STUDY and manifest.get("nominee") == NOMINEE
            and manifest.get("protocol_sha256") == PROTOCOL_PIN and manifest.get("strict_layout_sha256") == LAYOUT_PIN
            and manifest.get("development_receipt_sha256") == DEVELOPMENT_PIN
            and manifest.get("source_only") is True and manifest.get("contains_answer_orientation") is False
            and manifest.get("algorithm") == ALGORITHM and manifest.get("max_displacement_tokens") == CALIPER
            and manifest.get("candidate_limit") == LIMIT and manifest.get("total_families") == CASES,
            "unexpected source geometry lineage or matching rule")
    roster = read_pinned(geometry_stage / ROSTER, manifest["roster_sha256"], private=True)
    rows = roster["rows"]
    require(roster.get("study") == STUDY and len(rows) == len({row["id"] for row in rows}) == CASES,
            "the complete frozen source roster is required")
    for row in rows:
        validate_row(row)
    counts = Counter(row["match_status"] for row in rows)
    require(manifest["matched_families"] == counts["matched"]
            and manifest["failure_counts"] == {reason: counts[reason] for reason in FAILURES},
            "source geometry feasibility counts changed")
    return manifest, rows


def load_worker(geometry_stage, manifest_sha256, wire_path):
    """Join the blind roster to the exact compact token inputs in original order."""
    manifest, rows = admit_roster(geometry_stage, manifest_sha256)
    wire = read_pinned(wire_path, manifest["wire_sha256"], private=True)
    require(wire.get("study") == LAYOUT_STUDY and len(wire["rows"]) == CASES,
            "the complete registered token wire is required")
    cases = []
    for row, record in zip(rows, wire["rows"], strict=True):
        worlds = record["views"]["aligned_short"]
        require(row["id"] == record["id"] and len(worlds) == 3
                and all(len(pair) == 2 and all(len(words) == row["width"] and words[0] == 128000
                                              and all(type(token) is int and token >= 0 for token in words)
                                              for words in pair)
                        and pair[0][:row["receiver"]] == pair[1][:row["receiver"]] for pair in worlds),
                "the blind token wire lost its frozen order, width, BOS or causal prefix")
        cases.append(row | {"worlds": worlds})
    return manifest, cases


def checked_parent_code():
    require(sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() == PROTOCOL_PIN,
            "the frozen specificity protocol changed")
    for name, expected in SOURCE_CODE_PINS.items():
        require(sha256((HERE.parent / name).read_bytes()).hexdigest() == expected,
                f"frozen source implementation changed: {name}")
    for source in sorted({(HERE.parent / name).parent for name in SOURCE_CODE_PINS}, reverse=True):
        sys.path.insert(0, str(source))


def reconstruct(layout_stage, boundary_path, tokenizer_path, development_path):
    checked_parent_code()
    from edge_read import source_positions
    from native_short_intervene import load_short_layout
    from preoption_patch import load_positions

    owner_path(layout_stage, directory=True)
    development = read_pinned(development_path, DEVELOPMENT_PIN)
    require(development.get("nominee") == NOMINEE and development.get("decision") == "one_band_nominated"
            and development.get("sources_paired") == CASES
            and development.get("audit", {}).get("held_worlds_used_in_selection") is False,
            "the original development nomination did not authorize this source geometry")
    require(development.get("layout_manifest_sha256") == LAYOUT_PIN, "strict development layout lineage changed")
    layout = read_pinned(layout_stage / "short.safe.json", LAYOUT_PIN)
    key_pin, wire_pin, parent_pin = (layout[name] for name in ("key_sha256", "wire_sha256", "parent_layout_sha256"))
    boundary_pin = development["boundary_sha256"]
    require(key_pin == development["layout_key_sha256"], "the strict source key differs from development")
    parent = read_pinned(layout_stage / "layout.safe.json", parent_pin)
    wire = read_pinned(layout_stage / "short.wire.private.json", wire_pin, private=True)
    key = read_pinned(layout_stage / "short.key.private.json", key_pin, private=True)
    boundary = read_pinned(boundary_path, boundary_pin)
    cases = load_short_layout(layout, wire, wire_pin, key, key_pin, parent, parent_pin)
    tokenizer_pin = load_positions(cases, wire, key, layout, LAYOUT_PIN, boundary, tokenizer_path)
    rows, audits = [], []
    for case, key_row in zip(cases, key["rows"], strict=True):
        geometry = key_row["geometries"]["aligned_short"]
        original, _ = source_positions(geometry["evidence_blocks"], geometry["foil_blocks"],
                                       geometry["question_start"], BLOCK)
        row, audit = build_row(case | {"evidence": original, "receiver": case["preoption"] + 1}, geometry)
        rows.append(row)
        audits.append(audit)
    return rows, audits, {"strict_layout_sha256": LAYOUT_PIN, "wire_sha256": wire_pin, "key_sha256": key_pin,
                                 "parent_layout_sha256": parent_pin, "tokenizer_sha256": tokenizer_pin,
                                 "boundary_receipt_sha256": boundary_pin}


def summary(values):
    return {"minimum": min(values), "mean": mean(values), "maximum": max(values)} if values else None


def freeze(out, rows, audit, source_pins):
    require(len(rows) == len(audit) == CASES, "all frozen source families are required before release")
    for row in rows:
        validate_row(row)
    require(len({row["id"] for row in rows}) == CASES, "the source roster repeats a family case")
    counts = Counter(row["match_status"] for row in rows)
    nearest = [row["backgrounds"][0] for row in rows if row["backgrounds"]]
    roster_pin = write(out / ROSTER, {"study": STUDY, "rows": rows})
    manifest = source_pins | {
        "study": STUDY, "nominee": NOMINEE, "protocol_sha256": PROTOCOL_PIN,
        "development_receipt_sha256": DEVELOPMENT_PIN, "roster_sha256": roster_pin,
        "source_implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "total_families": CASES, "matched_families": counts["matched"],
        "failure_counts": {reason: counts[reason] for reason in FAILURES},
        "algorithm": ALGORITHM, "max_displacement_tokens": CALIPER, "block_width": BLOCK, "candidate_limit": LIMIT,
        "candidate_counts": dict(Counter(len(row["backgrounds"]) for row in rows)),
        "nearest_total_distance": summary([row["total_distance"] for row in nearest]),
        "nearest_matched_within_64": sum(row["within_64"] for row in nearest),
        "nearest_matched_positions": sum(len(row["positions"]) for row in nearest),
        "admissible_foil_tokens": summary([row["available_foil_tokens"] for row in audit]),
        "nonanchor_overlaps_sham_families": sum(row["nonanchor_overlaps_sham"] for row in audit),
        "source_only": True, "contains_answer_orientation": False,
    }
    manifest_pin = write(out / MANIFEST, manifest)
    return manifest_pin, manifest


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("layout-stage", "boundary-receipt", "tokenizer", "development-receipt", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    owner_path(args.out, directory=True)
    require(not any(args.out.iterdir()), "the geometry destination must be an empty owner directory")
    rows, audit, lineage = reconstruct(args.layout_stage, args.boundary_receipt, args.tokenizer, args.development_receipt)
    manifest_pin, manifest = freeze(args.out, rows, audit, lineage)
    admit_roster(args.out, manifest_pin)
    print(json.dumps({"manifest_sha256": manifest_pin, "matched_families": manifest["matched_families"],
                      "failure_counts": manifest["failure_counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
