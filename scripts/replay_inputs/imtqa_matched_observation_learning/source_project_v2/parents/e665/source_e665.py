"""Exact source replay, private corpus projection, and artifact custody for E665."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "parents" / "e658-v2"
sys.path.insert(0, str(PARENT))
import qualify_e658 as e658

ARMS = ("bare", "true", "reassigned")
METHODS = ("bm25", "e5")
AXES = ("row", "column")
STAGE_FILES = {
    "PROSPECTIVE_E665.md", "SOURCE_LOCK_E665.json", "source_e665.py", "rank_e665.py",
    "grade_e665.py", "run_e665.py", "fixture_e665.py", "fixture.safe.json", "README.md",
}
STAGE_MANIFEST = "E665_STAGE.sha256"
STUDY = "kam-e665-imtqa-mandarin-dev-attachment-v1"
WORKER = "worker"
OWNER = "owner"
BLIND_SAFE = "blind.safe.json"
BLIND = "blind.private.json"
KEY_SAFE = "grade-key.safe.json"
KEY = "grade-key.private.json"
SCORE_SAFE = "score.safe.json"
SCORE = "scores.private.json"
MAX_JSON = 8 * 1024 * 1024


Stop = e658.ScopeStop
require = e658.require
sha = e658.sha256
decode = e658.decode
read = e658.checked_bytes
hash_pin = e658.hash_pin


def wire(obj):
    try:
        return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
    except (ValueError, UnicodeError):
        raise Stop("nonrepresentable-wire-value") from None


def selected_stage(pin):
    require(hash_pin(pin), "stage-pin-format")
    raw = read(ROOT / STAGE_MANIFEST, 8192)
    require(sha(raw) == pin, "stage-pin")
    try:
        rows = [line.split("  ") for line in raw.decode("ascii").splitlines()]
        members = e658.distinct_dict((p, h) for h, p in rows)
    except ValueError:
        raise Stop("stage-manifest-format") from None
    require(members.keys() == STAGE_FILES, "stage-file-set")
    for name, digest in members.items():
        require(hash_pin(digest) and sha(read(ROOT / name, MAX_JSON)) == digest, "stage-member-pin")
    lock = decode(read(ROOT / "SOURCE_LOCK_E665.json", 8192))
    require(lock["study"] == STUDY, "stage-study-distinction")
    e658.verify_stage(PARENT, lock["e658_stage_sha256"])
    return lock


def require_fresh(path):
    require(not path.exists() and not path.is_symlink(), "fresh-output-required")


def private_dir(path):
    path.mkdir(mode=0o700, exist_ok=False)


def write_private(path, data):
    require(len(data) <= MAX_JSON, "outgoing-private-byte-cap")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
    return {"file": path.name, "bytes": len(data), "sha256": sha(data)}


def read_safe(directory, name, pin):
    require(hash_pin(pin), "receipt-pin-format")
    data = read(directory / name, 16384, private=True)
    require(sha(data) == pin, "owner-phase-receipt-pin")
    payload = decode(data)
    require(type(payload) is dict and payload.get("study") == STUDY, "owner-phase-study")
    return payload


def read_private(directory, name, claim):
    require(type(claim) is dict and claim.keys() == {"file", "bytes", "sha256"}
            and claim["file"] == name and type(claim["bytes"]) is int
            and 0 < claim["bytes"] <= MAX_JSON and hash_pin(claim["sha256"]), "private-file-binding")
    raw = read(directory / name, claim["bytes"], private=True)
    require(len(raw) == claim["bytes"] and sha(raw) == claim["sha256"], "private-file-pin")
    return decode(raw)


def pinned_census(owner, parent_stage, lock):
    raw = read(owner / "dev-census-v2" / "census.safe.json", 16384, private=True)
    require(sha(raw) == lock["e658_census_sha256"], "e658-exact-census-pin")
    prior = decode(raw)
    require(prior["status"] == "development-source-census"
            and prior["source_qualification_passed"] is False
            and prior["source_manifest_sha256"] == lock["e658_capture_sha256"]
            and prior["stage_sha256"] == lock["e658_stage_sha256"], "e658-closed-exact-scope")
    bodies, pins = e658.verified_capture(owner, lock["e658_capture_sha256"], parent_stage)
    require(prior["source_object_sha256"] == pins, "e658-source-object-pins")
    replay = e658.census(bodies, parent_stage)
    require(all(prior.get(key) == value for key, value in replay.items()), "e658-census-exact-replay")
    return bodies


def ordered_source(bodies, parent):
    denom = parent["denominators"]
    source_tables, _ = e658.author_records(decode(bodies[e658.TABLES]), "table_id",
                                          e658.TABLE_FIELDS, denom["tables"])
    questions, _ = e658.author_records(decode(bodies[e658.QUESTIONS]), "question_id",
                                      e658.QUESTION_FIELDS, denom["questions"])
    parsed = {key: e658.parse_table(record, denom["table_types"])
              for key, record in source_tables.items()}
    return source_tables, parsed, e658.exact_join(questions, parsed)


def normalized_value(value):
    if type(value) is str:
        return " ".join(unicodedata.normalize("NFC", value).split())
    return value


def clusters(raw_tables, tables):
    order = {key: i for i, key in enumerate(tables)}
    parents = list(range(len(order)))

    def root(idx):
        while parents[idx] != idx:
            parents[idx] = parents[parents[idx]]
            idx = parents[idx]
        return idx

    shared_roles = {}
    shared_bank = {}
    for key, table in tables.items():
        idx = order[key]
        lookup = {cid: ordinal for ordinal, cid in enumerate(table.cells)}
        geometry = tuple(tuple(lookup[cid] for cid in row) for row in table.original_grid)
        content = tuple(wire(normalized_value(raw_tables[key]["chinese_cell_value_list"][cid]))
                        for cid in table.cells)
        group_keys = ((shared_roles, (table.kind, table.dense_group)),
                      (shared_bank, (geometry, content)))
        for seen, group_key in group_keys:
            left, right = sorted((root(idx), root(seen.setdefault(group_key, idx))))
            parents[right] = left
    return {key: root(idx) for key, idx in order.items()}


def choose_roster(tables, groups):
    """Exact E658 scanner dispositions. Persist no author identity or truth to scorer."""
    results = []
    for (table_id, question), copies in groups.items():
        interpretations = {(kind, frozenset(answers)) for _, kind, answers in copies}
        if len(interpretations) != 1:
            continue
        source_index, kind, answers = copies[0]
        if kind != "single_cell" or len(answers) != 1:
            continue
        table = tables[table_id]
        answer = answers[0]
        target = table.cells.get(answer)
        if target is None or target.role != "pure_data" or not target.nonblank:
            continue
        row, col, r_headers, c_headers = e658.target_geometry(table, target)
        if not row or not col or any(e658.unique_nearest(lane)[0] is None
                                     for lane in (r_headers, c_headers)):
            continue
        results.append((source_index, table_id, question, answer, row, col))
    return results


def replacement(values):
    """Maximum exact changes among same-stratum assignments; stable original ordinals."""
    if not values:
        return []
    by_value = Counter(wire(value) for value in values)
    order = sorted(range(len(values)), key=lambda i: (wire(values[i]), i))
    shift = max(by_value.values())
    out = [None] * len(values)
    for offset, idx in enumerate(order):
        out[idx] = values[order[(offset + shift) % len(values)]]
    moved = sum(wire(a) != wire(b) for a, b in zip(values, out, strict=True))
    require(moved == len(values) - max(0, 2 * shift - len(values)), "sham-movement-optimality")
    return out


def carrier(table, originals):
    values = {idx: originals[idx] for idx in table.cells}
    bare = [[values[idx], None, None] for idx in table.cells]
    actual = [row.copy() for row in bare]
    pools = defaultdict(list)
    for ord_, (idx, cell) in enumerate(table.cells.items()):
        if not cell.nonblank or cell.role != "pure_data":
            continue
        _, _, row, col = e658.target_geometry(table, cell)
        for axis, options in enumerate((row, col), 1):
            header, _ = e658.unique_nearest(options)
            if header is None:
                continue
            actual[ord_][axis] = values[header]
            pools[(axis, table.cells[header].role)].append(ord_)

    reassigned = [row.copy() for row in actual]
    stats = {}
    for (axis, role), slots in pools.items():
        in_order = [actual[slot][axis] for slot in slots]
        placed = replacement(in_order)
        for slot, value in zip(slots, placed, strict=True):
            reassigned[slot][axis] = value
        stats[role] = {
            "axis": AXES[axis - 1], "attached_slots": len(slots),
            "moved_slots": sum(wire(x) != wire(y) for x, y in zip(in_order, placed, strict=True)),
        }
    return [bare, actual, reassigned], stats


def valid_scalar(x):
    return e658.valid_value(x)


def blind_shapes(payload, lock):
    require(type(payload) is dict and payload.keys() == {"tables", "requests"}, "blind-schema")
    tables, requests = payload["tables"], payload["requests"]
    require(type(tables) is list and len(tables) == lock["tables"] and type(requests) is list
            and len(requests) == lock["endpoints"], "blind-complete-roster")
    widths = []
    for views in tables:
        require(type(views) is list and len(views) == len(ARMS), "blind-arm-layout")
        require(all(type(arm) is list and arm for arm in views)
                and len({len(arm) for arm in views}) == 1, "blind-complete-bank")
        for rows in zip(*views, strict=True):
            require(all(type(row) is list and len(row) == 3 and all(valid_scalar(x) for x in row)
                        for row in rows), "blind-scalar-shape")
            b, t, s = rows
            require(b[1:] == [None, None] and wire(b[0]) == wire(t[0]) == wire(s[0])
                    and all((x is None) == (y is None) for x, y in zip(t[1:], s[1:])),
                    "blind-arm-common-carrier")
        for axis in (1, 2):
            require(Counter(wire(row[axis]) for row in views[1]) ==
                    Counter(wire(row[axis]) for row in views[2]), "blind-sham-attachment-multiset")
        widths.append(len(views[0]))
    request_widths = []
    used = set()
    for entry in requests:
        require(type(entry) is dict and entry.keys() == {"table", "question"}, "blind-request-schema")
        table = entry["table"]
        require(type(table) is int and 0 <= table < len(widths)
                and e658.present_string(entry["question"]), "blind-request-join")
        request_widths.append(widths[table])
        used.add(table)
    require(sum(request_widths) == lock["candidate_occurrences_per_arm"]
            and len(used) == lock["tables"], "blind-occurrence-roster")
    return request_widths


def project_payload(bodies, parent, lock):
    raw_tables, tables, groups = ordered_source(bodies, parent)
    roster = choose_roster(tables, groups)
    retained = set(row[1] for row in roster)
    selected = [idx for idx in tables if idx in retained]
    table_ord = {idx: ordinal for ordinal, idx in enumerate(selected)}
    comps = clusters(raw_tables, tables)
    bank_indices = {idx: {cid: ordinal for ordinal, cid in enumerate(tables[idx].cells)}
                    for idx in selected}
    views = []
    motion = defaultdict(Counter)
    for idx in selected:
        rendered, statistics = carrier(tables[idx], raw_tables[idx]["chinese_cell_value_list"])
        views.append(rendered)
        for role, numbers in statistics.items():
            motion[role].update({k: v for k, v in numbers.items() if k != "axis"})
    requests, keys = [], []
    for _, idx, question, target, row, col in roster:
        requests.append({"table": table_ord[idx], "question": question})
        ordinals = bank_indices[idx]
        keys.append({"cluster": comps[idx], "target": ordinals[target],
                     "row_rivals": [ordinals[j] for j in row],
                     "column_rivals": [ordinals[j] for j in col]})
    blind = {"tables": views, "requests": requests}
    blind_shapes(blind, lock)
    return blind, keys, dict(motion)


def project(owner, stage_pin, lock, dest):
    require_fresh(dest)
    parent = e658.verify_stage(PARENT, lock["e658_stage_sha256"])
    bodies = pinned_census(owner, parent, lock)
    blind, keys, motion = project_payload(bodies, parent, lock)

    private_dir(dest)
    worker, owner_path = dest / WORKER, dest / OWNER
    private_dir(worker)
    private_dir(owner_path)
    common = {"study": STUDY, "stage_sha256": stage_pin, "scope": lock["scope"],
              "e658_census_sha256": lock["e658_census_sha256"], "e660_stop_sha256": lock["e660_stop_sha256"],
              "endpoints": lock["endpoints"], "tables": lock["tables"],
              "candidate_occurrences_per_arm": lock["candidate_occurrences_per_arm"],
              "arms": list(ARMS)}
    safe = {**common, "status": "sealed-blind-owner-local-carrier",
            "contains_truth": False, "all_test_or_train_sources_unopened": True,
            "motion_by_role_on_unique_tables": motion,
            "private": write_private(worker / BLIND, wire(blind))}
    worker_pin = write_private(worker / BLIND_SAFE, wire(safe))["sha256"]
    key = {**common, "status": "sealed-owner-key", "blind_receipt_sha256": worker_pin,
           "private": write_private(owner_path / KEY, wire(keys))}
    key_pin = write_private(owner_path / KEY_SAFE, wire(key))["sha256"]
    return {"status": safe["status"], "blind_receipt_sha256": worker_pin,
            "owner_key_receipt_sha256": key_pin}


def load_blind(path, pin, stage_pin, lock):
    seal = read_safe(path, BLIND_SAFE, pin)
    require(seal["stage_sha256"] == stage_pin and seal["scope"] == lock["scope"]
            and seal["status"] == "sealed-blind-owner-local-carrier"
            and seal["contains_truth"] is False and seal["all_test_or_train_sources_unopened"] is True
            and seal["e658_census_sha256"] == lock["e658_census_sha256"]
            and seal["e660_stop_sha256"] == lock["e660_stop_sha256"]
            and seal["arms"] == list(ARMS) and all(seal[name] == lock[name]
                for name in ("endpoints", "tables", "candidate_occurrences_per_arm")), "blind-role-binding")
    payload = read_private(path, BLIND, seal["private"])
    widths = blind_shapes(payload, lock)
    return seal, payload, widths
