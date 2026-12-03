"""Qualify publisher WikiSQL single-cell fact swaps without evaluating a reader."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wikisql_structured_source"))
import qualify_e641 as w  # noqa: E402
from reservations import load_prior  # noqa: E402

STUDY = "kam-wikisql-fact-swap-fallback-v1"
ROLES = ("train", "development", "held")
COUNTS = (32, 12, 48)
E641_LOCK = "68442675b0f29df372fa1bd2534a59104f93764f161b645d6cb5d3a359ba2343"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
MIN_TOKENS, MAX_TOKENS = 128, 8192
MAX_EDIT_TOKENS = 8
ROUTING_BLOCK = 64


def file_sha(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rank(kind, *items):
    return w.digest((STUDY, kind, items))


def blind_rank(key, scope, identifier, item):
    encoded = w.canonical((STUDY, scope, identifier, item))
    return hmac.digest(key, encoded, "sha256")


def require_pin(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"Commitment mismatch for {path.name}")
    return expected


def load_e641():
    require_pin(w.LOCK_PATH, E641_LOCK)
    require_pin(Path(w.__file__), "ca4d4a5be36758951e33ec41d54315ac4c3a4c80c06755b3ee466795646ffb62")
    return json.loads(w.LOCK_PATH.read_bytes())


def role_of(component):
    bucket = int(rank("role", component)[:8], 16) % 100
    return "train" if bucket < 35 else "development" if bucket < 50 else "held"


def ordered_cell_edit(table, row, column, value):
    rows = list(table.rows)
    old = rows[row]
    rows[row] = old[:column] + (value,) + old[column + 1:]
    return replace(table, rows=tuple(rows))


def wsql_value(value, kind):
    exact = w.comparable(value, kind)
    return float(exact) if kind == "real" else exact


def verify_world(db, table, program, row, answer):
    """Reconcile each rendered grid with fresh typed SQLite and E641's exact evaluator."""
    physical = w.safe_table_name(table.table_id)
    column_spec = ",".join(f'"col{i}" {kind}' for i, kind in enumerate(table.types))
    db.execute(f'CREATE TABLE "{physical}" ({column_spec})')
    try:
        bindings = ",".join("?" for _ in table.header)
        db.executemany(f'INSERT INTO "{physical}" VALUES ({bindings})',
                       [tuple(wsql_value(value, kind) for value, kind in zip(record, table.types, strict=True))
                        for record in table.rows])
        geometry = w.reconcile(db, table)
        if w.execute(db, table, geometry, program) != {row}:
            return False
        sql_answer = db.execute(f'SELECT "col{program.column}" FROM "{physical}" WHERE rowid=?',
                                (row + 1,)).fetchone()[0]
        return (w.comparable(sql_answer, table.types[program.column], database=True)
                == w.comparable(answer, table.types[program.column]))
    finally:
        db.execute(f'DROP TABLE "{physical}"')


def line(row):
    return json.dumps([w.printable(cell) if cell is not None else None for cell in row],
                      ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def rendered(table):
    return "Table columns: " + line(table.header) + "\n" + "\n".join(
        f"Row {i}: " + line(row) for i, row in enumerate(table.rows, 1))


def prompt(grid, question, options):
    return ("Use the table to answer the question. Choose A or B.\n" + grid
            + "\nQuestion: " + question + "\nA. " + options[0] + "\nB. " + options[1] + "\nAnswer:")


def diff(before, after):
    if len(before) != len(after):
        return None
    indices = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    if not indices or len(indices) != indices[-1] + 1 - indices[0]:
        return None
    return indices[0], indices[-1] + 1


def contains(text, phrase):
    return w.text_key(phrase) in w.text_key(text)


def visible_value(value):
    if value is None:
        return False
    text = w.printable(value)
    return (0 < len(text.strip()) <= 100 and text == text.strip()
            and text.isprintable() and not any(p in text for p in ('"', '\\', '<|', '|>')))


def surface_class(text):
    # All numeric forms have distinguishable sign and decimal formatting, while names may vary in character length.
    try:
        w.numeric(text)
    except w.Unqualified:
        return "text"
    return "real", text.startswith(('+', '-')), text.count('.'), text.count(',')


def family_keys(table, question):
    return {("id", table.table_id), ("question", w.text_key(question))} | set(table.aliases())


def qualification(db, tokenizer, table, question, program, target, component, counts, blind_key):
    column = program.column
    old = table.rows[target][column]
    if not visible_value(old):
        return None
    old_surface = w.printable(old)
    if contains(question, old_surface):
        counts["original_answer_in_question"] += 1
        return None
    if any(cell is None for row in table.rows for cell in row):
        return None
    base = rendered(table)
    if len(base) > 45_000 or len(table.rows) < 3:
        return None
    old_class = surface_class(old_surface)

    def row_tokens(grid, i):
        return tokenizer.encode(f"\nRow {i + 1}: " + line(grid.rows[i]) + "\n", add_special_tokens=False).ids

    native_row_tokens = [row_tokens(table, i) for i in range(len(table.rows))]
    values = {i: row[column] for i, row in enumerate(table.rows) if i != target and visible_value(row[column])}
    old_key = w.collision_value(old)
    donors = sorted({i for i, value in values.items() if w.collision_value(value) != old_key
                     and surface_class(w.printable(value)) == old_class
                     and not contains(question, w.printable(value))},
                    key=lambda i: rank("donor", table.table_id, target, column, i))
    for donor in donors[:24]:
        new = values[donor]
        new_key = w.collision_value(new)
        new_surface = w.printable(new)
        between = ordered_cell_edit(table, target, column, new)
        if between.rows.count(between.rows[target]) != 1:
            continue
        local_gold = diff(native_row_tokens[target], row_tokens(between, target))
        if local_gold is None:
            counts["donor_local_token_shape"] += 1
            continue
        options = (old_surface, new_surface)
        subject = rank("case", component, table.table_id, w.text_key(question), target, column, donor)
        if blind_rank(blind_key, "answer-order", subject, "old-first")[0] % 2:
            options = options[::-1]
        both_orders = (options, options[::-1])

        def enc(grid):
            return [encode_prompt(tokenizer, prompt(grid, question, order)) for order in both_orders]

        factual, changed = enc(base), enc(rendered(between))
        if not MIN_TOKENS <= len(factual[0]) <= MAX_TOKENS or len(factual[0]) != len(factual[1]):
            counts["factual_layout_size"] += 1
            continue
        gold = [diff(a, b) for a, b in zip(factual, changed, strict=True)]
        if gold[0] is None or gold[0] != gold[1] or gold[0][1] - gold[0][0] > MAX_EDIT_TOKENS:
            counts["donor_token_shape"] += 1
            continue
        # There are two orthogonal controls available: the changed value must be from the native table,
        # while a sham edits a different, demonstrably nonselected row using a third native value.
        for sham in sorted(set(values) - {donor}, key=lambda i: rank("sham", subject, i))[:24]:
            sham_value = values[sham]
            sham_key = w.collision_value(sham_value)
            if sham_key in {old_key, new_key}:
                continue
            sham_class = surface_class(w.printable(sham_value))
            choices = sorted({i for i in values if i != sham and w.collision_value(values[i]) not in
                              {old_key, new_key, sham_key} and surface_class(w.printable(values[i])) == sham_class},
                             key=lambda i: rank("sham-donor", subject, sham, i))
            for picked in choices[:12]:
                placebo = ordered_cell_edit(table, sham, column, values[picked])
                if placebo.rows.count(placebo.rows[sham]) != 1:
                    continue
                local_noise = diff(native_row_tokens[sham], row_tokens(placebo, sham))
                if local_noise is None or local_noise[1] - local_noise[0] != gold[0][1] - gold[0][0]:
                    continue
                sham_ids = enc(rendered(placebo))
                noise = [diff(a, b) for a, b in zip(factual, sham_ids, strict=True)]
                if (noise[0] is None or noise[0] != noise[1]
                        or noise[0][1] - noise[0][0] != gold[0][1] - gold[0][0]
                        or not (noise[0][1] <= gold[0][0] or gold[0][1] <= noise[0][0])):
                    continue
                try:
                    if not all(verify_world(db, world, program, target, answer) for world, answer in
                               ((table, old), (between, new), (placebo, old))):
                        continue
                except (w.Unqualified, sqlite3.Error):
                    counts["edited_sql_parity_stop"] += 1
                    continue
                worlds = [("factual", factual, old_surface), ("changed", changed, new_surface),
                          ("sham", sham_ids, old_surface)]
                worlds.sort(key=lambda item: blind_rank(blind_key, "world-order", subject, item[0]))
                wire = {"id": subject, "worlds": [{"presentations": presentations}
                                                   for _, presentations, _ in worlds]}
                labels = [{"role": name, "expected": [order.index(answer) for order in both_orders]}
                          for name, _, answer in worlds]
                key = {"id": subject, "family": rank("family", component), "table_id": table.table_id,
                       "question": question, "answer_options": list(options), "target": [target, column],
                       "sham": [sham, column], "alternate_row": donor, "sham_donor_row": picked,
                       "factual_changed_token_span": list(gold[0]), "factual_sham_token_span": list(noise[0]),
                       "worlds": labels}
                stock_freq = Counter(w.collision_value(row[column]) for row in table.rows)
                changed_freq = Counter(w.collision_value(row[column]) for row in between.rows)
                frequency_can_flip = stock_freq[old_key] > stock_freq[new_key] and changed_freq[new_key] > changed_freq[old_key]
                diagnostics = {
                    "plurality_both_correct": bool(frequency_can_flip),
                    "edits_in_distinct_blocks": gold[0][0] // ROUTING_BLOCK != noise[0][0] // ROUTING_BLOCK,
                    "same_single_block_each": all(a // ROUTING_BLOCK == (b - 1) // ROUTING_BLOCK
                                                  for a, b in (gold[0], noise[0])),
                    "numeric_answer": table.types[column] == "real",
                    "multiple_filters": len(program.predicates) > 1,
                    "edit_token_count": gold[0][1] - gold[0][0],
                    "prompt_tokens": len(factual[0]),
                }
                return wire, key, diagnostics
        counts["same_celltype_token_sham_missing"] += 1
    return None


def encode_prompt(tokenizer, text):
    return [128000, *tokenizer.encode(text, add_special_tokens=False).ids]


def census(directory, lock, tokenizer, prior, blind_key):
    tables, questions = {}, defaultdict(lambda: defaultdict(list))
    for raw in w.json_lines(directory / "dev.tables.jsonl", lock["row_max_bytes"]):
        table = w.Table.parse(raw)
        w.require(table.table_id not in tables, "duplicate-release-table-id")
        tables[table.table_id] = table
    groups = w.Components(tables)
    names = Counter()
    for table in tables.values():
        for alias in table.aliases():
            groups.connect(alias, table.table_id)
        try:
            names[w.safe_table_name(table.table_id)] += 1
        except w.Unqualified:
            continue
    total = 0
    for raw in w.json_lines(directory / "dev.jsonl", lock["row_max_bytes"]):
        identifier, question = raw["table_id"], raw["question"]
        w.require(identifier in tables and type(question) is str and bool(w.text_key(question)),
                  "malformed-question-or-table-join")
        fingerprint = w.text_key(question)
        questions[identifier][fingerprint].append((question, w.structured(raw["sql"], tables[identifier])))
        groups.connect(("repeated-question", fingerprint), identifier)
        total += 1
    w.require(total == lock["development_questions"], "exact-development-question-count")
    counts = Counter(author_questions=total, original_tables=len(tables))
    table_families = defaultdict(list)
    reserved = set()
    for identifier, table in tables.items():
        component = groups.root(identifier)
        table_families[component].append(identifier)
        aliases = {("id", identifier)} | set(table.aliases())
        aliases.update(("question", question) for question in questions.get(identifier, {}))
        overlap = prior.overlap(aliases)
        if overlap:
            counts.update("prior_match_" + label for label in overlap)
            reserved.add(component)
    counts["components"] = len(table_families)
    counts["reserved_components"] = len(reserved)
    found = defaultdict(list)
    partitions = Counter()
    uri = (directory / "dev.db").as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as native, sqlite3.connect(":memory:") as edited:
        native.execute("PRAGMA query_only=ON")
        native.execute("PRAGMA trusted_schema=OFF")
        edited.execute("PRAGMA trusted_schema=OFF")
        for component in sorted(set(table_families) - reserved, key=lambda c: rank("selection", c)):
            role = role_of(component)
            partitions[role] += 1
            if len(found[role]) >= COUNTS[ROLES.index(role)]:
                continue
            ready = False
            for identifier in sorted(table_families[component], key=lambda tid: rank("table", tid)):
                if not questions.get(identifier) or ready:
                    continue
                table = tables[identifier]
                try:
                    if names[w.safe_table_name(identifier)] != 1:
                        continue
                    geometry = w.reconcile(native, table)
                except (w.Unqualified, sqlite3.Error):
                    counts["table_sql_parity_stop"] += 1
                    continue
                order = sorted(questions[identifier].items(), key=lambda pair: rank("question", identifier, pair[0]))
                for _, occurrences in order:
                    keys = {program for _, program in occurrences}
                    if len(keys) != 1:
                        counts["conflicting_duplicate_question"] += 1
                        continue
                    question = min(occurrences, key=lambda pair: pair[0])[0]
                    if not question.strip() or "\n" in question or '<|' in question or '|>' in question:
                        continue
                    try:
                        program = w.supported_program(next(iter(keys)), table)
                        rows = w.execute(native, table, geometry, program)
                    except (w.Unqualified, sqlite3.Error):
                        counts["author_program_stop"] += 1
                        continue
                    if len(rows) != 1:
                        counts["non_singleton_projection"] += 1
                        continue
                    counts["verified_singleton_questions_inspected"] += 1
                    candidate = qualification(edited, tokenizer, table, question, program, next(iter(rows)),
                                              component, counts, blind_key)
                    if candidate is not None:
                        found[role].append(candidate)
                        ready = True
                        break
    return found, counts, partitions


def write(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(w.canonical(payload) + b"\n")
    return file_sha(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "out", "tokenizer", "reserve-wtq", "reserve-tabfact", "reserve-oracle-parent", "blind-key",
                 "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reserve-tabver", type=Path, action="append", required=True)
    parser.add_argument("--reserve", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.out.is_symlink() or (args.out.stat().st_mode & 0o777) != 0o700:
        raise ValueError("A real mode-0700 owner directory is required")
    if any(args.out.iterdir()):
        raise ValueError("Owner output directory must begin empty")
    os.umask(0o077)
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.token_to_id("<|begin_of_text|>") != 128000:
        raise ValueError("Unexpected registered BOS")
    answer_labels = [tokenizer.encode(label, add_special_tokens=False).ids for label in ("A", "B")]
    if any(len(label) != 1 for label in answer_labels) or answer_labels[0] == answer_labels[1]:
        raise ValueError("Expected distinct single-token option labels")
    if args.blind_key.is_symlink() or (args.blind_key.stat().st_mode & 0o777) != 0o600:
        raise ValueError("The order blinding key must be an owner-only file")
    blind_key = args.blind_key.read_bytes()
    if len(blind_key) != 32:
        raise ValueError("The order blinding key must contain 32 byte values")
    lock = load_e641()
    prior, reservations = load_prior(args, file_sha)
    with TemporaryDirectory(prefix="kam-wikisql-fact-swap-") as scratch:
        directory = Path(scratch)
        transport = w.verified_member_stream(args.archive, directory, lock)
        found, counts, partitions = census(directory, lock, tokenizer, prior, blind_key)
    actual = {role: len(found[role]) for role in ROLES}
    requested = dict(zip(ROLES, COUNTS, strict=True))
    ready = actual == requested
    safe = {"study": STUDY, "qualified": ready, "source_only": True, "model_evaluated": False,
            "source_revision": lock["publisher_revision"], "source_split": "official development",
            "source_sha256": lock["archive_sha256"], "tokenizer_sha256": TOKENIZER,
            "blinding_key_sha256": sha256(blind_key).hexdigest(),
            "e641_source_lock_sha256": E641_LOCK, "e641_code_sha256": file_sha(Path(w.__file__)),
            "qualifier_sha256": file_sha(Path(__file__)), "reservation_parser_sha256": file_sha(Path(__file__).with_name("reservations.py")),
            "transport": transport, "reservations": reservations, "counts": dict(counts),
            "disjoint_family_partitions": dict(partitions), "selected": actual, "requested": requested,
            "component_unit": "transitive exact table/page ID/title/ordered and row-permuted bank/normalized question",
            "semantic_edit": "one projected nonpredicate cell and same-column nonselected-cell sham",
            "physical_edit": "two mirrored equal-length prompts, equal contiguous changed-token count, disjoint spans",
            "prior_scope": "only exact joins to enumerated reservation files and stated normalization; no pretraining claim"}
    profiles = {}
    for role in ROLES:
        metrics = [profile for _, _, profile in found[role]]
        if metrics:
            profiles[role] = {"prompt_tokens_min": min(row["prompt_tokens"] for row in metrics),
                              "prompt_tokens_max": max(row["prompt_tokens"] for row in metrics),
                              "edit_token_histogram": dict(Counter(row["edit_token_count"] for row in metrics)),
                              **{key: sum(row[key] for row in metrics) for key in
                                 ("plurality_both_correct", "edits_in_distinct_blocks", "same_single_block_each",
                                  "numeric_answer", "multiple_filters")}}
    safe["token_and_shortcut_diagnostics"] = profiles
    if ready:
        keys = [key for role in ROLES for _, key, _ in found[role]]
        if len({key["family"] for key in keys}) != len(keys) or len({key["id"] for key in keys}) != len(keys):
            raise ValueError("Role family or item overlap")
        commitments = {}
        for role in ROLES:
            commitments[role] = {}
            for index, sheet in ((0, "wire"), (1, "key")):
                payload = {"study": STUDY, "rows": [row[index] for row in found[role]]}
                commitments[role][sheet + "_sha256"] = write(args.out / f"{role}.{sheet}.private.json", payload)
        safe["private_commitments"] = commitments
    write(args.out / "qualification.safe.json", safe)
    print(json.dumps({"qualified": ready, "selected": actual, "reserved_components": counts["reserved_components"]}, sort_keys=True))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
