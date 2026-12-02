"""Offline ERASER MultiRC source capacity, with no ranking and no raw output."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import tarfile
import unicodedata


STUDY = "kam-eraser-multirc-qualification-e435-v1"
PROTOCOL = "393019666cbafa20efcde2e77d2ce9c0b1b1822e2ed30d1047212e47ade10b89"
ARCHIVE = "7d3364fad630d0949b40cc5c4b9fd7fac0ec9ebb3a31ffa92a491e3883edd826"
ARCHIVE_BYTES = 1_667_550
HEADER_AMENDMENT = "c8a03dd579713cb4e96f48583ed3cc3d2e847117b58b0e639cabddcaa715214b"
QUERY_AMENDMENT = "a2a6c81138692f509dc9c47cd899c33c555ad8d1995c4a137a90beaa9b7b15a6"
ROLES = {"train": (24_029, 400), "val": (3214, 56), "test": (4848, 83)}
EXPANDED = 64 * 1024**2
MAX_ENTRIES = 3000
DOC_BYTES = 128 * 1024
ANNOTATION_BYTES = 48 * 1024**2
HELD_MIN, FIT_MIN, TUNE_MIN = 80, 120, 40
QUESTION_DELIMITER = " || "
DOCID = re.compile(r"[A-Za-z0-9_. -]{1,120}\Z")
TOOL_DIR = Path(__file__).resolve().parent
EVIDENCE_FIELDS = {"text", "docid", "start_token", "end_token", "start_sentence", "end_sentence"}
REQUIRED = {"annotation_id", "query", "classification", "evidences"}
OPTIONAL = {"docids", "query_type"}
SAFE_FILES = {"README", "README.md", "README.txt", "LICENSE", "LICENSE.txt", ".gitignore"}
STAGE_FILES = {"PROSPECTIVE_E435.md", "qualify_e435.py", "fixture_e435.py", "README.md",
               "METADATA.safe.json", "GENERATED.safe.json", "TRANSPORT_HEADER_AMENDMENT.md", "QUERY_ENVELOPE_AMENDMENT.md"}


class Stop(ValueError):
    """A fixed safe error message."""


def need(condition, reason):
    if not condition:
        raise Stop(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def pin(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read(path, expected, limit, *, private=False):
    need(pin(expected) and path.is_absolute() and path.parent == path.parent.resolve(), "input-identity-or-path")
    fd = os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "input-file-size-or-type")
        if private:
            need(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600, "archive-owner-custody")
        raw = stream.read(limit + 1)
    need(len(raw) == info.st_size and digest(raw) == expected, "input-sha256-or-size")
    return raw


def verify_stage(expected):
    raw = read(TOOL_DIR / "E435_STAGE.sha256", expected, 4096)
    members = {}
    for line in raw.decode("ascii").splitlines():
        row = line.split("  ", maxsplit=1)
        need(len(row) == 2 and pin(row[0]) and row[1] in STAGE_FILES and row[1] not in members,
             "stage-roster")
        members[row[1]] = row[0]
    need(set(members) == STAGE_FILES and members["PROSPECTIVE_E435.md"] == PROTOCOL
         and members["TRANSPORT_HEADER_AMENDMENT.md"] == HEADER_AMENDMENT
         and members["QUERY_ENVELOPE_AMENDMENT.md"] == QUERY_AMENDMENT, "stage-prospect")
    for file, wanted in members.items():
        read(TOOL_DIR / file, wanted, 192 * 1024)


def strict_json(raw):
    def distinct(rows):
        values = {}
        for k, v in rows:
            need(k not in values, "duplicate-json-field")
            values[k] = v
        return values

    def forbidden(_):
        raise Stop("nonfinite-json-value")

    try:
        return json.loads(raw, object_pairs_hook=distinct, parse_constant=forbidden)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as err:
        raise Stop("invalid-encoding-or-json") from err


def allowed_doc_key(value):
    return type(value) is str and DOCID.fullmatch(value) is not None and value.strip() == value and value not in {".", ".."}


def regular_archive(raw):
    with gzip.GzipFile(fileobj=BytesIO(raw), mode="rb") as compressed:
        expanded = compressed.read(EXPANDED + 1)
    need(len(expanded) <= EXPANDED, "archive-expansion-cap")
    docs, annotations, names = {}, {}, set()
    extras = 0
    with tarfile.open(fileobj=BytesIO(expanded), mode="r:") as archive:
        for count, item in enumerate(archive, 1):
            need(count <= MAX_ENTRIES, "archive-entry-cap")
            canonical = item.name.removeprefix("./").removesuffix("/")
            need(canonical not in names and "\\" not in canonical, "archive-duplicate-or-unsafe-name")
            names.add(canonical)
            if item.isdir():
                need(canonical in ("multirc", "multirc/docs"), "archive-unknown-directory")
                continue
            need(item.isfile() and not item.issparse(), "archive-regular-files-only")
            parts = canonical.split("/")
            need(parts[0] == "multirc" and all(part not in (".", "..", "") for part in parts),
                 "archive-member-path")
            if len(parts) == 2 and parts[1] in SAFE_FILES:
                need(0 < item.size <= DOC_BYTES, "archive-metadata-member-cap")
                extras += 1
                continue
            if len(parts) == 2 and parts[1] in {role + ".jsonl" for role in ROLES}:
                mapping, key, maximum = annotations, parts[1].removesuffix(".jsonl"), ANNOTATION_BYTES
            else:
                need(len(parts) == 3 and parts[1] == "docs" and allowed_doc_key(parts[2]),
                     "archive-unknown-content-role")
                mapping, key, maximum = docs, parts[2], DOC_BYTES
            need(0 < item.size <= maximum and key not in mapping, "archive-member-bound-or-duplicate")
            member = archive.extractfile(item)
            need(member is not None, "archive-member-stream")
            with member as stream:
                file = stream.read(maximum + 1)
            need(len(file) == item.size, "archive-member-decoding")
            mapping[key] = file
    need(set(annotations) == set(ROLES) and docs, "archive-required-members")
    return docs, annotations, {"tar_bytes": len(expanded), "metadata_files": extras, "document_files": len(docs)}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def tokens(text):
    return tuple(word for word in text.strip().split(" ") if word)


@dataclass(frozen=True)
class Document:
    raw_key: str
    normalized_key: str
    sentences: tuple
    flat_tokens: tuple
    sentence_of_token: tuple


def document(blob):
    text = blob.decode("utf-8", errors="strict")
    need("\x00" not in text, "document-nontext")
    # Keep nonblank physical lines exactly, excluding only author blank-line boundary handling.
    rows = tuple(line for line in text.split("\n") if line.strip())
    per_line = tuple(tokens(row) for row in rows)
    flat = tuple(t for seq in per_line for t in seq)
    mapping = tuple(i for i, seq in enumerate(per_line) for _ in seq)
    need(rows and flat and len(rows) <= 4096 and len(flat) <= 65_536, "document-coordinate-capacity")
    return Document(digest(blob), digest(normalized(text).encode("utf-8")), rows, flat, mapping)


@dataclass(frozen=True)
class Option:
    document_id: str
    question: str
    option: str
    positive: object
    evidence_groups: list


@dataclass(frozen=True)
class Query:
    wording: str
    support_sentences: frozenset
    support_tokens: frozenset


def parse_options(raw, declared, documents):
    rows = raw.splitlines()
    need(len(rows) == declared and all(r.strip() for r in rows), "annotation-option-denominator")
    by_doc = defaultdict(lambda: defaultdict(list))
    identities, labels = set(), Counter()
    for line in rows:
        row = strict_json(line)
        need(type(row) is dict and REQUIRED <= set(row) <= REQUIRED | OPTIONAL
             and type(row["annotation_id"]) is str and row["annotation_id"] and row["annotation_id"] not in identities
             and type(row["query"]) is str and row["query"].count(QUESTION_DELIMITER) == 1
             and type(row["evidences"]) is list, "annotation-option-envelope")
        identities.add(row["annotation_id"])
        q, opt = row["query"].split(QUESTION_DELIMITER)
        nq = normalized(q)
        need(nq and not any(ch in q for ch in "\x00\r\n"),
             "annotation-question-delimiter-identity")
        declaration = row.get("docids")
        if declaration is None:
            declaration = []
        need(type(declaration) is list and all(allowed_doc_key(x) for x in declaration),
             "annotation-document-declaration")
        witnessed = set(declaration)
        for group in row["evidences"]:
            need(type(group) is list, "annotation-evidence-group-envelope")
            for evidence in group:
                need(type(evidence) is dict and allowed_doc_key(evidence.get("docid")),
                     "annotation-evidence-document-identity")
                witnessed.add(evidence["docid"])
        need(len(witnessed) == 1, "annotation-exact-single-document-binding")
        doc_id, = witnessed
        need(doc_id in documents, "annotation-document-missing")
        label = row["classification"]
        need(label in ("True", "False", None), "annotation-publisher-label")
        labels[{"True": "positive", "False": "negative", None: "absent"}[label]] += 1
        by_doc[doc_id][nq].append(Option(doc_id, q, opt, None if label is None else label == "True", row["evidences"]))
    return by_doc, identities, labels


def group_token_positions(group, document_id, d):
    need(group, "positive-evidence-empty")
    output = set()
    for row in group:
        need(set(row) <= EVIDENCE_FIELDS and {"text", "docid", "start_token", "end_token"} <= set(row)
             and row["docid"] == document_id, "positive-evidence-schema")
        start, end = row["start_token"], row["end_token"]
        need(type(start) is int and type(end) is int and 0 <= start < end <= len(d.flat_tokens),
             "positive-token-coordinates")
        surface = row["text"]
        if type(surface) is str:
            surface_tokens = tokens(surface)
        else:
            need(type(surface) is list and all(type(x) is str and tokens(x) == (x,) for x in surface),
                 "positive-evidence-exact-text")
            surface_tokens = tuple(surface)
        need(surface_tokens == d.flat_tokens[start:end], "positive-evidence-exact-text")
        first = row.get("start_sentence", -1)
        last = row.get("end_sentence", -1)
        need(type(first) is int and type(last) is int and (
            (first == -1 and last == -1) or (first == d.sentence_of_token[start] and last == d.sentence_of_token[end-1] + 1)),
            "positive-sentence-coordinate-parity")
        output.update(range(start, end))
    return frozenset(output)


def collapse(options, document_id, d):
    if len({x.question for x in options}) != 1:
        return None, "raw_question_forms_disagree"
    if any(not normalized(x.option) for x in options):
        return None, "blank_original_answer_option"
    if len({normalized(x.option) for x in options}) != len(options):
        return None, "duplicate_or_conflicting_option_form"
    if any(x.positive is None for x in options):
        return None, "option_label_absence"
    correct = [x for x in options if x.positive]
    if len(correct) < 2:
        return None, "fewer_than_two_positive_options"
    targets = []
    try:
        for option in correct:
            need(option.evidence_groups, "positive-evidence-empty")
            targets.extend(group_token_positions(g, document_id, d) for g in option.evidence_groups)
    except Stop as err:
        return None, str(err)
    if len(set(targets)) != 1:
        return None, "different_canonical_evidence_sets"
    positions = targets[0]
    return Query(correct[0].question, frozenset(d.sentence_of_token[i] for i in positions), positions), "clean_exact"


def scoped_hash(label, value):
    return digest(encode([STUDY, label, value]))


def components(parsed, docs):
    node_keys = {}
    index = defaultdict(list)
    nodes = sorted((role, doc) for role, roles in parsed.items() for doc in roles)
    for node in nodes:
        role, doc = node
        inventory = docs[doc]
        keys = [("docid", doc), ("raw", inventory.raw_key), ("normalized", inventory.normalized_key)]
        keys.extend(("question", question) for question in parsed[role][doc])
        node_keys[node] = keys
        for key in keys:
            index[key].append(node)
    # Each question key enters the graph even if its later support screen fails.
    seen, used_keys, out = set(), set(), []
    for node in nodes:
        if node in seen:
            continue
        pending, bound = [node], [node]
        seen.add(node)
        while pending:
            here = pending.pop()
            for key in node_keys[here]:
                if key in used_keys:
                    continue
                used_keys.add(key)
                for other in index[key]:
                    if other not in seen:
                        pending.append(other)
                        bound.append(other)
                        seen.add(other)
        out.append(tuple(sorted(bound)))
    links = Counter(k[0] for k, values in index.items() if len({role for role, _ in values}) > 1)
    return out, links


def one_twin(query_set):
    ordered = sorted(query_set, key=lambda q: (scoped_hash("question", q.wording), q.wording))
    for a, b in combinations(ordered, 2):
        x, y = a.support_sentences, b.support_sentences
        if x - y and y - x:
            return a, b
    return None


def support_summary(selected, docs):
    result = Counter()
    union, arities = Counter(), Counter()
    for node, pair in selected:
        a, b = pair
        x, y = a.support_sentences, b.support_sentences
        union[str(len(x | y))] += 1
        arities.update((str(len(x)), str(len(y))))
        result["equal_support_arity_pairs"] += int(len(x) == len(y))
        inv = docs[node[1]].sentences
        result["full_inventories_with_literal_duplicate_sentences"] += int(len(set(inv)) < len(inv))
        result["exact_sentence_duplicate_across_exclusive_roles"] += int(
            bool({inv[i] for i in x - y} & {inv[i] for i in y - x}))
        for k in (3, 5):
            result[f"shared_union_fits_at_{k}"] += int(len(x | y) <= k)
            result[f"both_separate_supports_fit_at_{k}"] += int(max(len(x), len(y)) <= k)
    return {"document_components": len(selected), "endpoint_queries": 2 * len(selected),
            "roles": dict(Counter(node[0] for node, _ in selected)), "capacity_and_duplicate_counts": dict(result),
            "support_arity_by_endpoint": dict(arities), "support_union_size_by_twin": dict(union)}


def qualify(doc_blobs, annotations, expected=ROLES):
    docs = {name: document(blob) for name, blob in doc_blobs.items()}
    option_rosters, annotation_ids, label_counts = {}, set(), {}
    for role in ROLES:
        option_count, doc_count = expected[role]
        role_rows, ids, label = parse_options(annotations[role], option_count, docs)
        need(len(role_rows) == doc_count and annotation_ids.isdisjoint(ids), "publisher-role-document-or-id-census")
        annotation_ids.update(ids)
        option_rosters[role] = role_rows
        label_counts[role] = dict(label)
    groups, cross_links = components(option_rosters, docs)
    query_roster, pair_roster, reason_counts = {}, {}, {}
    for role, by_doc in option_rosters.items():
        reasons = Counter()
        for doc_id, by_query in by_doc.items():
            clean = []
            for option_rows in by_query.values():
                q, why = collapse(option_rows, doc_id, docs[doc_id])
                reasons[why] += 1
                if q is not None:
                    clean.append(q)
            node = (role, doc_id)
            query_roster[node] = clean
            pair = one_twin(clean)
            if pair is not None:
                pair_roster[node] = pair
        reason_counts[role] = dict(reasons)

    pure = defaultdict(list)
    ceilings = Counter()
    fit, pool = defaultdict(Counter), []
    role_mix = Counter()
    for group in groups:
        roles = {role for role, _ in group}
        role_mix["+".join(sorted(roles))] += 1
        eligible = [node for node in group if node in pair_roster]
        if len(roles) == 1:
            role, = roles
            ceilings[role] += 1
            if role == "train":
                fixed = [(node, docs[node[1]].raw_key, docs[node[1]].normalized_key) for node in group]
                dest = "tuning" if int(scoped_hash("fit-tuning-allocation", fixed)[-2:], 16) < 64 else "fit"
                fit[dest]["all_component_count"] += 1
                observed = sum(len(query_roster[node]) for node in group)
                fit[dest]["clean_query_count"] += observed
                fit[dest]["components_with_any_clean_query"] += int(bool(observed))
                fit[dest]["components_with_a_twin"] += int(bool(eligible))
            if eligible:
                best = min(eligible, key=lambda node: (scoped_hash("within-role-document", node), node))
                pure[role].append((best, pair_roster[best]))
        if roles <= {"val", "test"}:
            ceilings["held_pooled"] += 1
            if eligible:
                best = min(eligible, key=lambda node: (node[0] != "test", scoped_hash("held-pool-document", node), node))
                pool.append((best, pair_roster[best]))
    n_test = len(pure["test"])
    n_pool = len(pool)
    return {
        "published_archive_role_counts": {role: {"document_nodes": len(ods),
            "original_option_annotation_rows": expected[role][0],
            "original_option_label_counts": label_counts[role],
            "question_collapse_reason_counts": reason_counts[role],
            "documents_with_a_twin_before_component_filter": sum((role, doc) in pair_roster for doc in ods)}
            for role, ods in option_rosters.items()},
        "exact_source_connected_components_by_role_set": dict(role_mix),
        "cross_role_witness_counts_by_binding": dict(cross_links),
        "role_safe_label_free_component_ceilings": dict(ceilings),
        "pure_role_pair_counts_after_component_filter": {
            role: support_summary(pure[role], docs) for role in ROLES},
        "fit_and_tuning_from_pure_train_only": {role: dict(fit[role]) for role in ("fit", "tuning")},
        "exploratory_publisher_val_and_test_pooled": support_summary(pool, docs),
        "decisions": {
            "pure_test_at_least_80_document_components": n_test >= HELD_MIN,
            "pooled_exploratory_at_least_80_document_components": n_pool >= HELD_MIN,
            "fit_at_least_120_clean_document_components": fit["fit"]["components_with_any_clean_query"] >= FIT_MIN,
            "tuning_at_least_40_clean_document_components": fit["tuning"]["components_with_any_clean_query"] >= TUNE_MIN,
            "pooled_scope_changes_pure_test_gate": False
        }
    }


def write(path, value):
    need(path.is_absolute() and path.parent == path.parent.resolve(), "owner-output-path")
    raw = encode(value)
    fd = os.open(path, os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage-sha256", required=True)
    a = parser.parse_args()
    try:
        verify_stage(a.stage_sha256)
        source = read(a.archive, ARCHIVE, ARCHIVE_BYTES, private=True)
        need(len(source) == ARCHIVE_BYTES, "publisher-compressed-length")
        docs, data, meta = regular_archive(source)
        result = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": a.stage_sha256,
                  "publisher_archive_sha256": ARCHIVE, "publisher_archive_bytes": len(source), "header_amendment_sha256": HEADER_AMENDMENT,
                  "query_amendment_sha256": QUERY_AMENDMENT, "archive_metadata": meta, "count_only": True, "models_opened": False,
                  "qualification": qualify(docs, data)}
        print(write(a.output, result))
    except Stop as err:
        print("e435-source-qualification-stopped " + str(err))
        raise SystemExit(2) from None
    except (tarfile.TarError, EOFError, OSError, ValueError, TypeError, KeyError, OverflowError):
        raise SystemExit("e435-source-qualification-stopped invalid-custody-or-format") from None

if __name__ == "__main__":
    main()
