"""Qualify fresh official-test WikiSQL families for the strict compact edge test."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
FALLBACK = HERE.parent / "oracle_value_path" / "wikisql_fallback"
CIRCUIT = FALLBACK.parent / "wikisql_circuit_geometry"
EDGE = FALLBACK.parent / "wikisql_edge_bundle"
for source in (FALLBACK, CIRCUIT, EDGE):
    sys.path.insert(0, str(source))

from qualify import TOKENIZER, file_sha, load_e641, qualification, require_pin, w, write  # noqa: E402
from reservations import load_prior  # noqa: E402
from native_layout import BLOCK, SOURCE_RECEIPT, WIDTH, owner_mode  # noqa: E402
from short_layout import case_layout, filler_atoms  # noqa: E402
from strict_short_layout import case_variant  # noqa: E402
from preoption_boundary import verify_preoption_row  # noqa: E402
from edge_read import source_positions  # noqa: E402


STUDY = "kam-wikisql-official-test-held-edge-source-v1"
EXPECTED_QUESTIONS = {"dev": 8421, "test": 15878}
REQUIRED = 48


def ordering(kind, *items):
    return w.digest((STUDY, kind, items))


def source_members(archive, root, lock):
    # The original bounded tar reader accepts a literal allowlist. Copy the
    # lock in memory and admit only dev identity carriers and the test trio.
    allow = ["data/dev.jsonl", "data/dev.tables.jsonl", "data/test.jsonl", "data/test.tables.jsonl", "data/test.db"]
    ignore = ["data/dev.db", "data/train.jsonl", "data/train.tables.jsonl", "data/train.db"]
    w.require(set(allow + ignore) == set(lock["development_members"] + lock["excluded_member_names"]),
              "publisher-archive-inventory-changed")
    transport = w.verified_member_stream(archive, root, lock | {"development_members": allow,
                                                               "excluded_member_names": ignore})
    transport["selected_member_seals"] = transport.pop("dev_member_seals")
    return transport


def identities(root, lock, prior):
    tables = {}
    questions = defaultdict(lambda: defaultdict(list))
    reservations = defaultdict(set)
    raw_population = Counter()
    for role in EXPECTED_QUESTIONS:
        for raw in w.json_lines(root / f"{role}.tables.jsonl", lock["row_max_bytes"]):
            table = w.Table.parse(raw)
            key = role, table.table_id
            w.require(key not in tables, "duplicate-publisher-table-in-role")
            tables[key] = table
            raw_population[f"{role}_tables"] += 1
    groups = w.Components(tables)
    for key, table in tables.items():
        aliases = {("id", table.table_id), *table.aliases()}
        for alias in sorted(aliases):
            groups.connect(alias, key)
        if key[0] == "test":
            reservations[key].update(prior.overlap(aliases))
    for role, expected in EXPECTED_QUESTIONS.items():
        for raw in w.json_lines(root / f"{role}.jsonl", lock["row_max_bytes"]):
            key, question = (role, raw["table_id"]), raw["question"]
            w.require(key in tables and isinstance(question, str) and w.text_key(question),
                      "missing-native-table-or-question-identity")
            normalized = w.text_key(question)
            groups.connect(("question", normalized), key)
            if role == "test":
                reservations[key].update(prior.overlap({("question", normalized)}))
                program = w.structured(raw["sql"], tables[key])
                questions[key][normalized].append((question, program))
            raw_population[f"{role}_questions"] += 1
        w.require(raw_population[f"{role}_questions"] == expected, "publisher-question-count-changed")

    dev_components = {groups.root(key) for key in tables if key[0] == "dev"}
    prior_groups = defaultdict(set)
    for key, aliases in reservations.items():
        if aliases:
            prior_groups[groups.root(key)].update(aliases)
    candidates = defaultdict(list)
    test_roots = Counter()
    for key in tables:
        if key[0] != "test":
            continue
        component = groups.root(key)
        test_roots[component] += 1
        if component not in dev_components and component not in prior_groups:
            candidates[component].append(key)
    raw_population.update(
        test_components=len(test_roots), test_components_linked_to_development=len(set(test_roots) & dev_components),
        test_components_linked_to_prior=len(prior_groups),
        test_components_linked_to_both=len(dev_components & prior_groups.keys()),
        test_components_after_all_exclusions=len(candidates),
        remaining_test_tables=sum(map(len, candidates.values())),
    )
    matches = Counter(label for aliases in prior_groups.values() for label in aliases)
    return tables, questions, candidates, dict(raw_population), dict(matches)


def layout_check(candidate, tokenizer, atoms):
    raw_wire, raw_key, profile = candidate
    native = [world["presentations"] for world in raw_wire["worlds"]]
    parent = {"id": raw_wire["id"], "views": {"native_short": native}}
    compact_wire, compact_key = case_layout(raw_wire, raw_key, parent, tokenizer, atoms)
    strict_wire, strict_key, _, _ = case_variant(raw_wire, raw_key, compact_wire, compact_key, tokenizer, atoms)
    geometry = strict_key["geometries"]["aligned_short"]
    question, width = geometry["question_start"], geometry["width"]
    preoption = verify_preoption_row(strict_wire, strict_key, tokenizer)
    if not 0 < question < preoption + 1 < width < WIDTH:
        raise ValueError("out-of-scope compact width or receiver slice")
    evidence, background = source_positions(geometry["evidence_blocks"], geometry["foil_blocks"], question, BLOCK)
    if not set(range(*geometry["gold_span"])).issubset(evidence):
        raise ValueError("registered evidence does not contain the gold cell")
    return profile | {"strict_width": width, "source_tokens": len(evidence),
                      "background_tokens": len(background), "option_query_rows": width - preoption - 1}


def qualify(root, tables, questions, candidates, tokenizer, blind_key):
    metrics, counts = [], Counter()
    names = Counter()
    for (role, identifier) in tables:
        if role == "test":
            try:
                names[w.safe_table_name(identifier)] += 1
            except w.Unqualified:
                continue

    def inspect_table(key, component, native, edited, atoms):
        table = tables[key]
        if key not in questions:
            return None
        counts["test_tables_inspected"] += 1
        try:
            if names[w.safe_table_name(table.table_id)] != 1:
                raise w.Unqualified("ambiguous-physical-table-name")
            geometry = w.reconcile(native, table)
        except (w.Unqualified, sqlite3.Error):
            counts["native_table_parity_stop"] += 1
            return None
        for normalized in sorted(questions[key], key=lambda q: ordering("question", key, q)):
            counts["unique_test_question_forms_inspected"] += 1
            occurrences = questions[key][normalized]
            annotated = {program for _, program in occurrences}
            if len(annotated) != 1:
                counts["conflicting_duplicate_question"] += 1
                continue
            question = min(text for text, _ in occurrences)
            if not question.strip() or "\n" in question or "<|" in question or "|>" in question:
                counts["ineligible_question_surface"] += 1
                continue
            try:
                program = w.supported_program(next(iter(annotated)), table)
                selected_rows = w.execute(native, table, geometry, program)
            except (w.Unqualified, sqlite3.Error):
                counts["author_program_stop"] += 1
                continue
            if len(selected_rows) != 1:
                counts["non_singleton_projection"] += 1
                continue
            counts["verified_singleton_questions_inspected"] += 1
            candidate = qualification(edited, tokenizer, table, question, program, next(iter(selected_rows)),
                                      component, counts, blind_key)
            if candidate is None:
                counts["single_fact_layout_candidate_miss"] += 1
                continue
            counts["single_fact_candidates"] += 1
            try:
                return layout_check(candidate, tokenizer, atoms)
            except ValueError:
                counts["strict_compact_or_causal_geometry_stop"] += 1
        return None

    atoms = filler_atoms(tokenizer)
    uri = (root / "test.db").as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as native, sqlite3.connect(":memory:") as edited:
        native.execute("PRAGMA query_only=ON")
        native.execute("PRAGMA trusted_schema=OFF")
        edited.execute("PRAGMA trusted_schema=OFF")
        for component in sorted(candidates, key=lambda item: ordering("family", item)):
            counts["unreserved_test_components_inspected"] += 1
            for key in sorted(candidates[component], key=lambda item: ordering("table", item)):
                profile = inspect_table(key, component, native, edited, atoms)
                if profile is not None:
                    metrics.append(profile)
                    break
            if len(metrics) == REQUIRED:
                break
    return metrics, dict(counts)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "out", "tokenizer", "reserve-wtq", "reserve-tabfact", "reserve-oracle-parent", "blind-key",
                 "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reserve-tabver", type=Path, action="append", required=True)
    parser.add_argument("--reserve", type=Path, action="append", required=True)
    args = parser.parse_args()
    owner_mode(args.out, 0o700)
    w.require(not any(args.out.iterdir()), "fresh-owner-only-output-required")
    owner_mode(args.archive, 0o600)
    owner_mode(args.blind_key, 0o600)
    blind_key = args.blind_key.read_bytes()
    w.require(len(blind_key) == 32, "owner-role-order-key-length")
    require_pin(args.tokenizer, TOKENIZER)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    w.require(tokenizer.token_to_id("<|begin_of_text|>") == 128000, "tokenizer-bos-drift")
    previous = FALLBACK / "qualification.safe.json"
    require_pin(previous, SOURCE_RECEIPT)
    old = json.loads(previous.read_bytes())
    lock = load_e641()
    prior, reservation_receipt = load_prior(args, file_sha)
    w.require(reservation_receipt == old["reservations"], "exact-historical-reservation-projection-changed")
    with TemporaryDirectory(prefix="kam-wikisql-held-edge-private-") as temporary:
        root = Path(temporary)
        transport = source_members(args.archive, root, lock)
        tables, questions, candidate_components, populations, reservation_matches = identities(root, lock, prior)
        accepted, attrition = qualify(root, tables, questions, candidate_components, tokenizer, blind_key)
    result = {
        "study": STUDY, "publisher_revision": lock["publisher_revision"],
        "publisher_archive_sha256": lock["archive_sha256"], "source_roles": "official test, official dev identities only",
        "prior_source_receipt_sha256": file_sha(previous), "tokenizer_sha256": TOKENIZER,
        "code_sha256": {path.name: file_sha(path) for path in
                        (Path(__file__), FALLBACK / "qualify.py", FALLBACK / "reservations.py", Path(w.__file__),
                         FALLBACK / "native_layout.py", FALLBACK / "short_layout.py", FALLBACK / "strict_short_layout.py",
                         CIRCUIT / "preoption_boundary.py", EDGE / "edge_read.py")},
        "owner_order_key_sha256": sha256(blind_key).hexdigest(), "source_only": True,
        "model_evaluated": False, "private_candidate_rows_or_roles_written": False,
        "required_independent_components": REQUIRED, "qualified_independent_components": len(accepted),
        "status": "source-capacity-pass" if len(accepted) == REQUIRED else "source-capacity-miss",
        "population": populations, "prior_component_match_reasons": reservation_matches,
        "searched_exhaustively": len(accepted) < REQUIRED, "selected_search_counts": attrition,
        "reservation_receipt": reservation_receipt, "transport": transport,
    }
    if accepted:
        result["candidate_profiles"] = {
            "ranges": {name: [min(row[name] for row in accepted), max(row[name] for row in accepted)] for name in
                       ("prompt_tokens", "strict_width", "edit_token_count", "source_tokens", "option_query_rows")},
            "counts": {name: sum(row[name] for row in accepted) for name in
                       ("numeric_answer", "multiple_filters", "plurality_both_correct")},
        }
    write(args.out / "capacity.safe.json", result)
    print(json.dumps({key: result[key] for key in ("status", "qualified_independent_components", "population",
                                                   "selected_search_counts")}, sort_keys=True))
    return 0 if len(accepted) == REQUIRED else 2


if __name__ == "__main__":
    raise SystemExit(main())
