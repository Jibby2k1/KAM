"""Qualify and seal an independent source-only WikiSQL three-fact cohort."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import frozen_population as population
import reserve_triad_pool as reserve
from triad_cells import _swap, select_triad, w
from triad_layout import BLOCK, ORDERS, WIDTH_CAP, Layout, complete_layout, initial_geometry
from qualify import verify_world, visible_value


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-three-fact-source-qualification-v1"
CASES = 48
ROLES = {"native": 0, "alternate_one": 1, "alternate_two": 2, "same_answer": 0}
WORKER_WIRE = "aligned-token-wire.private.json"
WORKER_GEOMETRY = "triad-geometry.private.json"
OWNER_ORIENTATION = "world-orientation.private.json"
QUALIFICATION = "qualification.safe.json"
MANIFEST = "handoff.safe.json"
require = reserve.require


@dataclass(frozen=True)
class Accepted:
    component: tuple[str, str]
    table_key: tuple[str, str]
    question_digest: str
    layout: Layout


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def classify_layout_stop(error):
    """Bucket fixed exceptions without exporting prompts or exception strings."""
    text = str(error)
    for phrase, stop in (
        ("outside non-anchor evidence", "anchor_or_missing_evidence"),
        ("compact context", "context_cap"),
        ("crosses a registered boundary", "token_boundary"),
        ("same changed-token interval", "target_span_mismatch"),
        ("can be seen by an evidence sender", "balance_visible_to_evidence"),
        ("directly names", "answer_in_question"),
        ("changed token alignment", "counterfactual_token_alignment"),
        ("choice order changed", "option_order_alignment"),
    ):
        if phrase in text:
            return stop
    return "other_layout_constraint"


def inspect_question(table, question, program, target, edited_db, tokenizer, counts):
    answer = table.rows[target][program.column]
    if not visible_value(answer):
        counts["target_surface_stop"] += 1
        return None
    try:
        starts, cutoff = initial_geometry(table, program, target, question, tokenizer)
    except ValueError as error:
        counts["initial_layout_stop"] += 1
        counts[f"initial_layout_{classify_layout_stop(error)}"] += 1
        return None

    layouts = []

    def verify(candidate):
        counts["triad_candidate_pairs_inspected"] += 1
        try:
            layout = complete_layout(candidate, question, tokenizer)
        except ValueError as error:
            counts["candidate_layout_stop"] += 1
            counts[f"candidate_layout_{classify_layout_stop(error)}"] += 1
            return False

        left, right = candidate.donor_rows
        same_answer = _swap(table, left, right, program.column)
        worlds = (*candidate.worlds, same_answer)
        expected = (*candidate.options, candidate.options[0])
        try:
            verified = all(verify_world(edited_db, world, program, target, answer)
                           for world, answer in zip(worlds, expected, strict=True))
        except (w.Unqualified, sqlite3.Error):
            verified = False
        if not verified:
            counts["independent_sqlite_stop"] += 1
            return False

        layouts.append(layout)
        return True

    chosen = select_triad(table, program, cell_starts=starts, evidence_cutoff=cutoff, token_match=verify)
    if chosen is None:
        counts["no_qualified_triad_for_question"] += 1
        return None
    require(len(layouts) == 1 and chosen.target_row == target,
            "native selection or three-fact acceptance changed its singleton row")
    return layouts[0]


def inspect_table(table, forms, names, native_db, edited_db, tokenizer, counts):
    counts["test_tables_inspected"] += 1
    try:
        if names[w.safe_table_name(table.table_id)] != 1:
            raise w.Unqualified("ambiguous-physical-table-name")
        native_layout = w.reconcile(native_db, table)
    except (w.Unqualified, sqlite3.Error):
        counts["native_table_parity_stop"] += 1
        return None

    order = population.frozen.ordering
    table_key = ("test", table.table_id)
    for normalized in sorted(forms, key=lambda text: order("question", table_key, text)):
        counts["unique_test_question_forms_inspected"] += 1
        occurrences = forms[normalized]
        authors = {program for _, program in occurrences}
        if len(authors) != 1:
            counts["conflicting_duplicate_question"] += 1
            continue
        question = min(text for text, _ in occurrences)
        if not question.strip() or question.splitlines() != [question] or "<|" in question or "|>" in question:
            counts["ineligible_question_surface"] += 1
            continue
        try:
            program = w.supported_program(next(iter(authors)), table)
            selected = w.execute(native_db, table, native_layout, program)
        except (w.Unqualified, sqlite3.Error):
            counts["author_program_stop"] += 1
            continue
        if len(selected) != 1:
            counts["non_singleton_projection"] += 1
            continue
        counts["verified_singleton_questions_inspected"] += 1
        target, = selected
        layout = inspect_question(table, question, program, target, edited_db, tokenizer, counts)
        if layout is not None:
            return w.digest(("normalized_question", normalized)), layout
    return None


def scan(folder, tables, questions, candidates, tokenizer, *, required=CASES):
    """Scan the reverse frozen root tail and admit at most one case per component."""
    expected = sorted(candidates, key=reserve.family_order, reverse=True)
    require(list(candidates) == expected and 0 < required <= len(candidates),
            "the triad census must use the frozen reverse family scan and a feasible cohort size")
    registry = Counter()
    for (role, identifier) in tables:
        if role == "test":
            try:
                registry[w.safe_table_name(identifier)] += 1
            except w.Unqualified:
                continue

    kept, visited, counts = [], [], Counter()
    uri = (folder / "test.db").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as native, sqlite3.connect(":memory:") as edited:
        native.execute("PRAGMA query_only=ON")
        native.execute("PRAGMA trusted_schema=OFF")
        edited.execute("PRAGMA trusted_schema=OFF")
        for component, members in candidates.items():
            visited.append(component)
            for key in sorted(members, key=lambda item: population.frozen.ordering("table", item)):
                if not questions.get(key):
                    counts["tables_without_author_questions"] += 1
                    continue
                result = inspect_table(tables[key], questions[key], registry, native, edited, tokenizer, counts)
                if result is not None:
                    question_digest, layout = result
                    kept.append(Accepted(component, key, question_digest, layout))
                    break
            else:
                counts["families_without_qualified_case"] += 1
            if len(kept) == required:
                break
    if not (len(kept) == len({item.component for item in kept}) <= required
            and len(visited) == len(set(visited)) == len(kept) + counts["families_without_qualified_case"]
            and all(item.table_key in candidates[item.component] for item in kept)):
        raise RuntimeError("the reverse source scan did not preserve its complete disjoint family prefix")
    return kept, visited, dict(counts)


def opaque(key, purpose, identity):
    return hmac.digest(key, reserve.canonical((STUDY, purpose, identity)), "sha256").hex()


def owner_keys(path, forbidden):
    reserve.owner_path(path)
    master = path.read_bytes()
    pin = sha256(master).hexdigest()
    require(len(master) == 32 and pin not in forbidden, "a fresh independent 32-byte owner key is required")
    order, handles = (hmac.digest(master, reserve.canonical((STUDY, label)), "sha256")
                      for label in ("presentation-order", "opaque-handles"))
    return order, handles, pin


def render_cases(accepted, order_key, handle_key):
    wire, geometry, orientation = [], [], []
    for row in accepted:
        layout = row.layout
        identifier = opaque(handle_key, "case", (row.component, row.table_key, row.question_digest))
        family = opaque(handle_key, "family", row.component)
        world_order = sorted(range(len(ROLES)), key=lambda i: opaque(order_key, "world", (identifier, i)))
        order_order = sorted(range(len(ORDERS)), key=lambda i: opaque(order_key, "options", (identifier, i)))
        wire.append({"id": identifier, "presentations": [[layout.worlds[world][i] for i in order_order]
                                                          for world in world_order]})
        geometry.append({"id": identifier, "width": layout.width, "question_start": layout.question,
                         "receiver": layout.receiver, "evidence": layout.evidence})
        orientation.append({"id": identifier, "family": family, "option_orders": [ORDERS[i] for i in order_order],
                            "worlds": [{"role": tuple(ROLES)[i], "expected": [layout.expected[i][j] for j in order_order]}
                                       for i in world_order]})
    return tuple({"study": STUDY, "rows": rows} for rows in (wire, geometry, orientation))


def sheet_rows(document, expected):
    require(set(document) == {"study", "rows"} and document["study"] == STUDY and len(document["rows"]) == expected,
            "unexpected triad sheet study, schema or size")
    return document["rows"]


def worker_cases(wire, geometry, *, expected=CASES):
    cases, seen = [], set()
    for row, positions in zip(sheet_rows(wire, expected), sheet_rows(geometry, expected), strict=True):
        identifier = row["id"]
        require(set(row) == {"id", "presentations"} and set(positions) == {"id", "width", "question_start",
                                                                        "receiver", "evidence"}
                and identifier == positions["id"] and is_digest(identifier) and identifier not in seen,
                "the blind handoff has unexpected or repeated case identities")
        seen.add(identifier)
        width, question, receiver, evidence = (positions[key] for key in ("width", "question_start", "receiver", "evidence"))
        require(all(type(x) is int for x in (width, question, receiver))
                and 0 < question < receiver < width < WIDTH_CAP and evidence
                and all(type(pos) is int for pos in evidence) and BLOCK <= evidence[0] <= evidence[-1] < question
                and evidence[0] % BLOCK == 0 and (evidence[-1] + 1) % BLOCK == 0
                and tuple(evidence) == tuple(range(evidence[0], evidence[-1] + 1)),
                "invalid triad sender block geometry or receiver suffix")
        worlds = row["presentations"]
        require(len(worlds) == len(ROLES) and all(len(presentations) == len(ORDERS) for presentations in worlds)
                and all(len(ids) == width and ids[0] == 128000 and ids[receiver] == 32
                        and all(type(token) is int and token >= 0 for token in ids)
                        for presentations in worlds for ids in presentations)
                and len({tuple(ids) for world in worlds for ids in world}) == len(ROLES) * len(ORDERS),
                "the blind triad is not four distinct complete native six-order worlds")
        require(all(all(ids[:receiver] == world[0][:receiver] for ids in world) for world in worlds)
                and all(all(ids[question:] == control[question:] for ids, control in zip(world, worlds[0], strict=True))
                        for world in worlds),
                "answer order changed a world prefix or the shared question and options")
        cases.append(positions | {"worlds": worlds})
    return cases


def owner_rows(sheet, case_ids):
    rows = sheet_rows(sheet, len(case_ids))
    families = set()
    for identifier, row in zip(case_ids, rows, strict=True):
        require(set(row) == {"id", "family", "option_orders", "worlds"} and row["id"] == identifier
                and is_digest(row["family"]) and row["family"] not in families, "unexpected owner triad identity or family")
        families.add(row["family"])
        orders, worlds = row["option_orders"], row["worlds"]
        require(len(orders) == len(ORDERS) and {tuple(order) for order in orders} == set(ORDERS)
                and all(type(choice) is int for order in orders for choice in order)
                and len(worlds) == len(ROLES) and {item["role"] for item in worlds} == set(ROLES)
                and all(set(item) == {"role", "expected"}
                        and all(type(slot) is int for slot in item["expected"])
                        and list(item["expected"]) == [order.index(ROLES[item["role"]]) for order in orders]
                        for item in worlds),
                "owner orientation does not encode the four roles across all six option orders")
    return rows


def source_lineage(reservation_pin):
    require(is_digest(reservation_pin), "an independent family reservation commitment is required")
    return {"study": STUDY, "source_protocol_sha256": reserve.SOURCE_PROTOCOL_SHA256,
            "reservation_manifest_sha256": reservation_pin, "first_capacity_sha256": reserve.FIRST_CAPACITY_SHA256,
            "second_capacity_sha256": reserve.SECOND_CAPACITY_SHA256}


def admit_handoff(bundle, manifest_pin, *, reservation_manifest_sha256, expected=CASES):
    reserve.owner_path(bundle, directory=True)
    reserve.owner_path(bundle / MANIFEST)
    reserve.owner_path(bundle / QUALIFICATION)
    manifest = reserve.read_pinned(bundle / MANIFEST, manifest_pin)
    lineage = source_lineage(reservation_manifest_sha256)
    require(all(manifest.get(k) == v for k, v in lineage.items()) and manifest.get("cases") == expected
            and manifest.get("model_executed") is False and manifest.get("worker_contains_answer_orientation") is False
            and set(manifest["files_sha256"]) == {WORKER_WIRE, WORKER_GEOMETRY, OWNER_ORIENTATION}
            and all(is_digest(pin) for pin in manifest["files_sha256"].values()), "invalid triad handoff commitments")
    receipt = reserve.read_pinned(bundle / QUALIFICATION, manifest["source_qualification_sha256"])
    require(all(receipt.get(k) == v for k, v in lineage.items()) and receipt["status"] == "source-capacity-pass"
            and receipt["source_only"] is True and receipt["model_evaluated"] is False
            and receipt["qualified_independent_components"] == receipt["required_independent_components"] == expected
            and receipt["selected_reserved_family_overlap"] == 0, "the triad cohort did not pass its source-only gate")
    return manifest


def load_worker(bundle, manifest_pin, *, reservation_manifest_sha256, expected=CASES):
    manifest = admit_handoff(bundle, manifest_pin, reservation_manifest_sha256=reservation_manifest_sha256, expected=expected)
    worker = bundle / "worker"
    reserve.owner_path(worker, directory=True)
    sheets = []
    for name in (WORKER_WIRE, WORKER_GEOMETRY):
        reserve.owner_path(worker / name)
        sheets.append(reserve.read_pinned(worker / name, manifest["files_sha256"][name]))
    return worker_cases(*sheets, expected=expected)


def load_owner(bundle, manifest_pin, case_ids, *, reservation_manifest_sha256, expected=CASES):
    manifest = admit_handoff(bundle, manifest_pin, reservation_manifest_sha256=reservation_manifest_sha256, expected=expected)
    owner = bundle / "owner"
    reserve.owner_path(owner, directory=True)
    reserve.owner_path(owner / OWNER_ORIENTATION)
    sheet = reserve.read_pinned(owner / OWNER_ORIENTATION, manifest["files_sha256"][OWNER_ORIENTATION])
    require(len(case_ids) == len(set(case_ids)) == expected, "unexpected complete owner case roster")
    return owner_rows(sheet, case_ids)


def release_handoff(out, sheets, receipt, *, expected=CASES):
    reservation_pin = receipt["reservation_manifest_sha256"]
    with TemporaryDirectory(prefix=".triad-handoff-", dir=out) as temporary:
        root = Path(temporary)
        (root / "worker").mkdir(mode=0o700)
        (root / "owner").mkdir(mode=0o700)
        wire, geometry, orientation = sheets
        files = {WORKER_WIRE: reserve.write_private(root / "worker" / WORKER_WIRE, wire),
                 WORKER_GEOMETRY: reserve.write_private(root / "worker" / WORKER_GEOMETRY, geometry),
                 OWNER_ORIENTATION: reserve.write_private(root / "owner" / OWNER_ORIENTATION, orientation)}
        source_pin = reserve.write_private(root / QUALIFICATION, receipt)
        manifest = source_lineage(reservation_pin) | {
            "cases": expected, "source_qualification_sha256": source_pin, "files_sha256": files,
            "model_executed": False, "worker_contains_answer_orientation": False,
        }
        manifest_pin = reserve.write_private(root / MANIFEST, manifest)
        checked = load_worker(root, manifest_pin, reservation_manifest_sha256=reservation_pin, expected=expected)
        load_owner(root, manifest_pin, [item["id"] for item in checked], reservation_manifest_sha256=reservation_pin,
                   expected=expected)
        root.rename(out / "handoff")
    return manifest_pin, source_pin


def geometry_summary(accepted):
    geometry = {}
    if accepted:
        for name, value in (("width", lambda x: x.width), ("question_start", lambda x: x.question),
                            ("receiver_tokens", lambda x: x.width - x.receiver),
                            ("sender_tokens", lambda x: len(x.evidence))):
            values = [value(row.layout) for row in accepted]
            geometry[name] = [min(values), max(values)]
    return geometry


def qualify(args):
    os.umask(0o077)
    reserve.owner_path(args.out, directory=True)
    require(not any(args.out.iterdir()), "three-fact qualification needs a fresh owner destination")
    manifest, reserved = reserve.load_reservation(args.reservation_bundle, args.reservation_manifest_sha256)
    lineage = source_lineage(args.reservation_manifest_sha256)
    with population.verified_population(args) as (folder, tables, questions, groups, first, second):
        require(groups == reserved, "the supplied independent pool does not replay on the pinned publisher graph")
        key_order, key_handles, owner_pin = owner_keys(
            args.new_owner_key, {first["owner_order_key_sha256"], second["owner_key_sha256"]})
        population.frozen.require_pin(args.tokenizer, first["tokenizer_sha256"])
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        require([tokenizer.token_to_id(token) for token in ("<|begin_of_text|>", "A", "B", "C")] == [128000, 32, 33, 34],
                "the pinned native tokenizer BOS or output choice IDs changed")
        candidates = reserve.triad_trial_families(groups)
        other_source = frozenset().union(*(reserve.member_keys(groups[name]) for name in reserve.GROUPS[:-1]))
        require(all(other_source.isdisjoint(members) for members in candidates.values()),
                "the independent triad reserve touches a historical or half-confirmation family")
        accepted, visited, counts = scan(folder, tables, questions, candidates, tokenizer)
    complete = len(accepted) == CASES
    receipt = lineage | {
        "status": "source-capacity-pass" if complete else "source-capacity-miss",
        "required_independent_components": CASES, "qualified_independent_components": len(accepted),
        "reserved_triad_components": len(candidates), "visited_triad_components": len(visited),
        "visited_prefix_sha256": reserve.digest(reserve.canonical(visited)),
        "triad_reserve_sha256": manifest["group_sha256"]["triad_pool"],
        "search_exhausted": len(visited) == len(candidates),
        "selected_reserved_family_overlap": 0, "source_only": True, "model_evaluated": False,
        "selected_search_counts": counts, "source_geometry_ranges": geometry_summary(accepted),
        "publisher_archive_sha256": first["publisher_archive_sha256"], "publisher_revision": first["publisher_revision"],
        "tokenizer_sha256": first["tokenizer_sha256"], "owner_key_sha256": owner_pin,
        "code_sha256": {name: reserve.digest((HERE / name).read_bytes()) for name in
                        ("qualify_triad.py", "triad_cells.py", "triad_layout.py", "reserve_triad_pool.py", "frozen_population.py")},
    }
    if not complete:
        source_pin = reserve.write_private(args.out / QUALIFICATION, receipt)
        return {"status": receipt["status"], "source_qualification_sha256": source_pin}, 2

    sheets = render_cases(accepted, key_order, key_handles)
    handoff_pin, source_pin = release_handoff(args.out, sheets, receipt)
    return {"status": receipt["status"], "cases": CASES, "handoff_sha256": handoff_pin,
            "source_qualification_sha256": source_pin}, 0


def main():
    parser = ArgumentParser(description=__doc__)
    population.add_population_args(parser)
    for name in ("out", "tokenizer", "reservation-bundle", "new-owner-key"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reservation-manifest-sha256", required=True)
    result, status = qualify(parser.parse_args())
    print(json.dumps(result, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
