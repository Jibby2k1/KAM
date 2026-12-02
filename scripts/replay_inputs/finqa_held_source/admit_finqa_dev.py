"""Owner-local source admission for the one pinned FinQA development object."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata

HERE = Path(__file__).resolve().parent
LOCK_SHA = "a187fa5304d1545ed1d22281c9f885c685f7e37ac484c07887e3b3fd3e3e8aac"
STUDY = "kam-finqa-native-retrieval-source-dev-v1"
SITE_ID = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]{0,63})/([0-9]{4})/page_([0-9]{1,8})\.pdf-([0-9]{1,8})\Z"
)
CANDIDATE_ID = re.compile(r"(text|table)_(0|[1-9][0-9]{0,6})\Z")
HEX = re.compile(r"[a-f0-9]{64}\Z")


class Stop(ValueError):
    """Safe reason code, without source text or row details."""


def require(ok, code):
    if not ok:
        raise Stop(code)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_sha(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=True, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("ascii")


def no_duplicate(items):
    out = {}
    for key, value in items:
        require(key not in out, "duplicate-json-field")
        out[key] = value
    return out


def no_constant(_constant):
    raise Stop("nonfinite-json")


def decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicate, parse_constant=no_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("source-json") from None


def load_lock():
    raw = (HERE / "SOURCE_LOCK.json").read_bytes()
    require(sha256(raw) == LOCK_SHA, "stage-source-lock")
    lock = decode(raw)
    require(lock["study"] == STUDY and lock["allowed_role"]["name"] == "official-development"
            and sha256((HERE / "FINQA_PROSPECT.md").read_bytes()) == lock["prospective_sha256"],
            "stage-prospective-pin")
    return lock


def open_owner_source(path, role, source_sha):
    require(type(source_sha) is str and bool(HEX.fullmatch(source_sha)), "invalid-expected-sha256")
    require(path.is_absolute() and path.parent == path.parent.resolve(),
            "owner-source-path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_uid == os.geteuid(), "owner-source-custody")
        require(info.st_size == role["bytes"], "pinned-source-size")
        raw = source.read(role["bytes"] + 1)
    require(len(raw) == role["bytes"] and git_sha(raw) == role["git_blob_sha1"]
            and sha256(raw) == source_sha, "pinned-source-object")
    return raw


def checked_text(value):
    require(type(value) is str, "source-text-type")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise Stop("source-text-unicode") from None
    require(all((ord(ch) >= 32 and ord(ch) != 127) or ch in "\r\n\t" for ch in value),
            "source-text-control")
    return value


def document_arrays(pre_text, table, post_text):
    require(type(pre_text) is list and type(post_text) is list and type(table) is list and bool(table),
            "source-document-shape")
    pre = tuple(checked_text(t) for t in pre_text)
    post = tuple(checked_text(t) for t in post_text)
    matrix = []
    for row in table:
        require(type(row) is list and bool(row), "source-table-row")
        matrix.append(tuple(checked_text(cell) for cell in row))
    return pre, tuple(matrix), post


def authored_row_text(corner, columns, label, cells):
    pieces = [corner] if corner else []
    pieces.extend(f"the {label} of {name} is {value} ;" for name, value in zip(columns, cells))
    return " ".join(part for part in " ".join(pieces).split(" ") if part).strip()


def generate_candidates(pre, matrix, post):
    candidates = []
    for zone, source in (("pre", pre), ("post", post)):
        for text in source:
            ordinal = len(candidates)
            candidates.append({"ordinal": ordinal, "kind": "text", "zone": zone, "text": text})
    corner, *columns = matrix[0]
    for label, *cells in matrix:
        ordinal = len(candidates)
        candidates.append({
            "ordinal": ordinal, "kind": "table", "zone": "table", "corner": corner, "columns": columns,
            "row_label": label, "cells": cells, "author_text": authored_row_text(corner, columns, label, cells),
        })
    return candidates


def reference_candidates(pre, matrix, post):
    """Independent walk of author local IDs and exact neutral renderer."""
    source_count = len(pre) + len(post)
    rows = []
    for index in range(source_count):
        before = index < len(pre)
        literal = pre[index] if before else post[index - len(pre)]
        rows.append((f"text_{index}", "text", "pre" if before else "post", literal))
    header = matrix[0]
    for index, cell_row in enumerate(matrix):
        text = header[0] + " " if header[0] else ""
        for col in range(1, min(len(header), len(cell_row))):
            text += f"the {cell_row[0]} of {header[col]} is {cell_row[col]} ; "
        text = re.sub(r" +", " ", text).strip()
        rows.append((f"table_{index}", "table", "table", text))
    return rows


def audited_carrier(question, pre_text, table, post_text):
    """Only the question and the three publisher document arrays enter this interface."""
    question = checked_text(question)
    require(bool(question.strip()), "blank-author-question")
    pre, matrix, post = document_arrays(pre_text, table, post_text)
    candidates = generate_candidates(pre, matrix, post)
    reference = reference_candidates(pre, matrix, post)
    require(len(candidates) == len(reference), "candidate-count-parity")
    for ordinal, (candidate, (_, kind, zone, expected)) in enumerate(zip(candidates, reference, strict=True)):
        require(candidate["ordinal"] == ordinal and candidate["kind"] == kind and candidate["zone"] == zone,
                "candidate-order-parity")
        if kind == "text":
            require(candidate["text"] == expected, "text-byte-parity")
        else:
            table_row = matrix[ordinal - len(pre) - len(post)]
            require(candidate["author_text"] == expected and candidate["row_label"] == table_row[0]
                    and candidate["cells"] == list(table_row[1:]) and candidate["corner"] == matrix[0][0]
                    and candidate["columns"] == list(matrix[0][1:]), "table-row-byte-parity")
    return {"question": question, "candidates": candidates}, tuple(row[0] for row in reference), matrix


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def candidate_fingerprint(candidates, *, use_normalized):
    def normalize_tree(value):
        if type(value) is str:
            return normalized(value)
        if type(value) is list:
            return [normalize_tree(x) for x in value]
        return value

    values = [{k: normalize_tree(v) if use_normalized else v for k, v in row.items() if k != "author_text"}
              for row in candidates]
    return sha256(encode(values))


def parse_author_id(value):
    match = SITE_ID.fullmatch(value) if type(value) is str else None
    require(match is not None, "unresolved-report-id")
    company, year, page, _question_ordinal = match.groups()
    return company, f"{company}/{year}", f"{company}/{year}/page_{page}.pdf"


@dataclass(frozen=True)
class Item:
    ordinal: int
    author_id: str
    company: str
    report: str
    page: str
    pool_sha: str
    normalized_pool_sha: str
    question_sha: str
    candidate_ids: tuple
    carrier: dict
    matrix: tuple


def make_items(raw, expected_rows):
    source = decode(raw)
    require(type(source) is list and len(source) == expected_rows and expected_rows > 0,
            "full-development-denominator")
    items, seen = [], set()
    for ordinal, record in enumerate(source):
        require(type(record) is dict and {"id", "pre_text", "post_text", "table", "qa"} <= set(record)
                and type(record["qa"]) is dict and "question" in record["qa"], "source-record-carrier")
        author_id = record["id"]
        company, report, page = parse_author_id(author_id)
        require(author_id not in seen, "duplicate-author-question-id")
        seen.add(author_id)
        carrier, candidate_ids, matrix = audited_carrier(record["qa"]["question"], record["pre_text"],
                                                          record["table"], record["post_text"])
        candidates = carrier["candidates"]
        exact_pool = candidate_fingerprint(candidates, use_normalized=False)
        normalized_pool = candidate_fingerprint(candidates, use_normalized=True)
        items.append(Item(ordinal, author_id, company, report, page, exact_pool, normalized_pool,
                          sha256(encode(normalized(carrier["question"]))), candidate_ids, carrier, matrix))
    return source, items


def gold_addresses(item, qa):
    declared = qa.get("gold_inds")
    require(type(declared) is dict and len(declared) > 0, "publisher-support-map")
    authority = {candidate_id: ordinal for ordinal, candidate_id in enumerate(item.candidate_ids)}
    positive = []
    for tag, annotation in declared.items():
        require(type(tag) is str and bool(CANDIDATE_ID.fullmatch(tag)) and tag in authority,
                "publisher-support-id-outside-inventory")
        require(type(annotation) is str, "publisher-support-payload-type")
        positive.append(authority[tag])
    return tuple(sorted(positive))


def gold_record(item, qa):
    program = checked_text(qa.get("program"))
    require(bool(program.strip()) and "exe_ans" in qa, "publisher-program-or-answer")
    res = qa["exe_ans"]
    try:
        finite_number = type(res) in (int, float) and isfinite(res)
    except OverflowError:
        finite_number = False
    require(finite_number or (type(res) is str and bool(checked_text(res).strip())), "publisher-answer-type")
    positive = gold_addresses(item, qa)
    return {
        "ordinal": item.ordinal, "author_id": item.author_id, "candidate_pool_sha256": item.pool_sha,
        "gold_ordinals": list(positive), "gold_ids": [item.candidate_ids[i] for i in positive],
        "program": program, "exe_ans": res, "table": item.matrix,
    }


def report_components(items):
    parent = list(range(len(items)))
    witnesses = {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for item in items:
        links = (("report", item.report), ("normalized-pool", item.normalized_pool_sha),
                 ("question-and-pool", (item.question_sha, item.normalized_pool_sha)))
        for witness in links:
            a, b = root(item.ordinal), root(witnesses.setdefault(witness, item.ordinal))
            parent[max(a, b)] = min(a, b)
    group = {}
    return [group.setdefault(root(i), len(group)) for i in range(len(items))]


def group_census(items, components):
    counts = Counter(components)
    per_page, per_pool = defaultdict(set), defaultdict(set)
    for item in items:
        per_page[item.page].add(item.pool_sha)
        per_pool[item.normalized_pool_sha].add(item.report)
    return {
        "companies": len({x.company for x in items}),
        "company_year_reports": len({x.report for x in items}),
        "source_pages": len(per_page),
        "pages_with_multiple_exact_inventories": sum(len(x) > 1 for x in per_page.values()),
        "exact_candidate_inventories": len({x.pool_sha for x in items}),
        "normalized_candidate_inventories": len(per_pool),
        "normalized_inventories_shared_across_reports": sum(len(x) > 1 for x in per_pool.values()),
        "normalized_question_forms": len({x.question_sha for x in items}),
        "strict_report_components": len(counts),
        "largest_component_rows": max(counts.values()),
        "train_dev_overlap_measured": False,
        "train_source_opened": False,
    }


def structural_twins(items, gold, components, paired_source):
    grouped = defaultdict(list)
    cap = paired_source["registered_max_gold_arity"]
    for item, answer in zip(items, gold, strict=True):
        if len(answer["gold_ordinals"]) <= cap:
            grouped[(item.page, item.pool_sha)].append((item, answer))
    eligible = []
    for rows in grouped.values():
        for (a, aa), (b, bb) in combinations(rows, 2):
            one, two = set(aa["gold_ordinals"]), set(bb["gold_ordinals"])
            if a.question_sha == b.question_sha or len(one) != len(two) or not (one - two and two - one):
                continue
            if aa["exe_ans"] == bb["exe_ans"]:
                continue
            if Counter(a.carrier["candidates"][i]["kind"] for i in one) != Counter(
                    b.carrier["candidates"][i]["kind"] for i in two):
                continue
            require(components[a.ordinal] == components[b.ordinal], "matched-report-component")
            eligible.append((a.ordinal, b.ordinal))
    used, chosen, per_group = set(), [], Counter()
    for a, b in sorted(eligible):
        group = components[a]
        if a not in used and b not in used and per_group[group] < paired_source["maximum_pairs_per_component"]:
            chosen.append((a, b))
            used.update((a, b))
            per_group[group] += 1
    safe = {
        "same_page_same_inventory_candidate_groups": sum(len(rows) >= 2 for rows in grouped.values()),
        "eligible_structural_edges": len(eligible),
        "greedy_disjoint_pairs": len(chosen),
        "greedy_pair_components": len(per_group),
        "structural_floor_pass": len(chosen) >= paired_source["minimum_structural_pairs"]
                                and len(per_group) >= paired_source["minimum_report_components"],
        "token_length_or_operand_matched_oracle_capacity_measured": False,
    }
    return chosen, safe


def materialize(raw, role, paired_source):
    source, items = make_items(raw, role["rows"])
    # Freeze the natural candidate wire before any gold lookup.
    payloads = [encode({"ordinal": item.ordinal, **item.carrier}) for item in items]
    wire = b"".join(payloads)
    components = report_components(items)
    groups = group_census(items, components)
    raw_tables = {}
    for item in items:
        raw_tables.setdefault(item.pool_sha, item.matrix)
    extra_nonempty = sum(bool(cell.strip()) for table in raw_tables.values() for row in table
                         for cell in row[len(table[0]):])
    ragged_rows = sum(len(row) != len(table[0]) for table in raw_tables.values() for row in table)
    require(extra_nonempty == 0, "unmatched-nonempty-table-cell-unsupported")
    gold = [gold_record(item, record["qa"]) for item, record in zip(items, source, strict=True)]
    pairs, twin_census = structural_twins(items, gold, components, paired_source)
    group_index = [{"ordinal": item.ordinal, "author_id": item.author_id, "company": item.company,
                    "report": item.report, "page": item.page, "component": component,
                    "candidate_ids": item.candidate_ids, "candidate_pool_sha256": item.pool_sha,
                    "normalized_candidate_pool_sha256": item.normalized_pool_sha,
                    "normalized_question_sha256": item.question_sha}
                   for item, component in zip(items, components, strict=True)]
    address = {"rows": [{"ordinal": g["ordinal"], "support_ordinals": g["gold_ordinals"]} for g in gold],
               "structural_twin_ordinal_pairs": pairs, "blind_wire_sha256": sha256(wire)}
    result = {
        "blind-wire.jsonl": wire,
        "owner-group-index.jsonl": b"".join(encode(row) for row in group_index),
        "address-only-intervention.json": encode(address),
        "owner-grade-key.jsonl": b"".join(encode(row) for row in gold),
    }
    census = {
        "questions": len(items),
        "ordered_candidate_instances": sum(len(x.candidate_ids) for x in items),
        "unique_inventory_ragged_table_rows": ragged_rows,
        "unique_inventory_nonempty_extra_cells": extra_nonempty,
        "questions_with_duplicate_candidate_surface": sum(
            len({row.get("author_text", row.get("text")) for row in x.carrier["candidates"]}) < len(x.candidate_ids)
            for x in items),
        "questions_gold_arity_exceeds_three": sum(len(g["gold_ordinals"]) > 3 for g in gold),
        "groups": groups,
        "native_twins": twin_census,
    }
    return result, census


def write_exclusive(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def owner_output(destination, safe, private):
    require(destination.is_absolute() and destination.parent == destination.parent.resolve()
            and destination.parent.is_dir() and not destination.exists()
            and not destination.is_symlink(), "owner-output-must-be-fresh")
    work = Path(tempfile.mkdtemp(prefix=".finqa-source-", dir=destination.parent))
    try:
        write_exclusive(work / "source.safe.json", encode(safe))
        if private:
            folder = work / "owner-private"
            folder.mkdir(mode=0o700)
            for name, payload in private.items():
                write_exclusive(folder / name, payload)
        require(not destination.exists() and not destination.is_symlink(), "owner-output-must-be-fresh")
        work.rename(destination)
    finally:
        if work.exists():
            shutil.rmtree(work)


def run(args):
    lock = load_lock()
    role = lock["allowed_role"]
    raw = open_owner_source(args.input, role, args.source_sha256)
    common = {
        "study": STUDY, "commit": lock["commit"], "source_role": role["name"], "source_bytes": len(raw),
        "source_git_blob_sha1": role["git_blob_sha1"], "source_sha256": args.source_sha256,
        "source_lock_sha256": LOCK_SHA, "prospective_sha256": lock["prospective_sha256"],
        "projector_sha256": sha256(Path(__file__).read_bytes()), "all_native_data_owner_local": True,
        "prediction_opened": False, "train_opened": False, "test_opened": False,
    }
    try:
        private, census = materialize(raw, role, lock["paired_source"])
    except Stop as error:
        safe = common | {"status": "stopped_before_carrier", "stop": str(error), "private_wires_written": False}
        owner_output(args.output, safe, {})
    else:
        safe = common | {"status": "complete_development_source_projection", "private_wires_written": True,
                         "census": census, "artifacts": {name: sha256(data) for name, data in private.items()}}
        owner_output(args.output, safe, private)
    return safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    try:
        safe = run(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        raise SystemExit("owner-source-local-error") from None
    print(encode({"status": safe["status"], "source_safe_sha256": sha256(encode(safe))}).decode(), end="")
    if safe["status"] != "complete_development_source_projection":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
