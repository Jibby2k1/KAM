"""Owned NCG source syntax, identity closure and exact three-record capacity."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from acquire_ncg import (
    STUDY, SourceStop, admit_rights, canonical, digest, read_private_path, require, source_authority,
    strict_json, valid_sha, verified_snapshot,
)


UNITS = ("experimental-setup", "hyperparameters")
PREDICATES = {"=", "is", "was", "has", "set to", "is set to", "was set to", "equal to"}
ROLE = {
    "learning rate": "learning_rate", "dropout": "dropout", "dropout rate": "dropout",
    "batch size": "batch_size", "number of layers": "layer_count",
    "hidden size": "hidden_size", "hidden dimension": "hidden_size",
    "embedding size": "embedding_width", "embedding dimension": "embedding_width",
    "epochs": "epoch_count", "number of epochs": "epoch_count",
}
NORMALIZER = "kam-ncg-nfkc-casefold-unicode-ln-24word-owner-v1"
MANDATORY = {"qasper", "scifact", "mulms"}
OPTIONAL = {"hotpotqa", "2wikimultihopqa", "natural_questions", "quac", "maven", "wikisql", "other_publication"}
HISTORICAL_MINIMUM = {"qasper": 976, "scifact": 5_183, "mulms": 36}
TYPES = ("stable_id", "title", "ordered_body", "passage24")
PUBLICATION_NS = {
    "arxiv": re.compile(r"[0-9]{4}\.[0-9]{4,5}"),
    "arxiv_version": re.compile(r"[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]*"),
    "acl_anthology": re.compile(r"(?:[A-Z][0-9]{2}-[0-9]{4}|[0-9]{4}\.[a-z0-9][a-z0-9_-]*\.[0-9]+)"),
    "doi": re.compile(r"10\.[0-9]{4,9}/[\x21-\x7e]+"),
    "s2_corpus": re.compile(r"[1-9][0-9]*"),
    "s2_paper": re.compile(r"[0-9a-f]{40}"),
    "pubmed": re.compile(r"[1-9][0-9]*"),
}
HISTORICAL_NS = {**PUBLICATION_NS, **{name: re.compile(r"[\x21-\x7e]{1,200}") for name in MANDATORY | OPTIONAL}}
UNSAFE_WITNESS = re.compile(
    r"\b(?:no|not|never|neither|nor|without|approximately|about|around|roughly|maybe|or|versus|"
    r"between|up to|at least|at most|larger|smaller|higher|lower|instead|if|when|unless|only|"
    r"except|while|during|depending|before|after|for|under|with)\b", re.IGNORECASE
)
SCALAR = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE](?P<exponent>[+-]?[0-9]{1,2}))?(?P<percent> *%)?")
INTEGER = re.compile(r"[0-9]{1,32}")
WORDS = re.compile(r"\S+")


@dataclass(frozen=True)
class Line:
    text: str
    offset: int
    words: tuple

    def span(self, start, stop):
        return self.text[self.words[start][0]:self.words[stop - 1][1]]

    def byte_span(self, start, stop):
        return (self.offset + len(self.text[:self.words[start][0]].encode("utf-8")),
                self.offset + len(self.text[:self.words[stop - 1][1]].encode("utf-8")))


@dataclass(frozen=True)
class Witness:
    directory: str
    unit: str
    role: str
    predicate: str
    value: Fraction
    payload_type: str
    units: str
    sentence: int
    spans: tuple
    byte_spans: tuple
    native_order: tuple
    graph_path: tuple
    flat_ordinal: int

    def signature(self):
        return (self.unit, self.role, self.predicate, self.native_order, self.payload_type, self.units)

    def first(self):
        return (self.sentence, self.spans, self.unit, self.graph_path, self.flat_ordinal)


def squash(text):
    return " ".join(text.split())


def term(text):
    return squash(unicodedata.normalize("NFKC", text).casefold())


def identity_words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple("".join(c if unicodedata.category(c)[0] in "LN" else " " for c in normalized).split())


def fingerprint(words):
    return sha256(" ".join(words).encode("utf-8")).hexdigest()


def source_lines(raw):
    lines = []
    offset = 0
    try:
        for packet in raw.splitlines(keepends=True):
            line = packet.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
            require(all(ord(c) >= 32 or c == "\t" for c in line) and "\ufeff" not in line, "native_unsafe_control")
            lines.append(Line(line, offset, tuple((m.start(), m.end()) for m in WORDS.finditer(line))))
            offset += len(packet)
    except UnicodeError:
        raise SourceStop("native_invalid_utf8") from None
    require(offset == len(raw) and lines, "native_line_geometry")
    return tuple(lines)


def annotation_lines(raw):
    try:
        return [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    except UnicodeError:
        raise SourceStop("annotation_invalid_utf8") from None


def sentence_indices(raw, lines):
    marked = set()
    for item in annotation_lines(raw):
        require(re.fullmatch(r"[1-9][0-9]{0,7}", item), "sentence_index_schema")
        index = int(item) - 1
        require(0 <= index < len(lines) and lines[index].words and index not in marked, "sentence_index_geometry")
        marked.add(index)
    require(marked, "empty_sentence_index")
    return marked


def character_tokens(line, lo, hi):
    starts = {pair[0]: i for i, pair in enumerate(line.words)}
    ends = {pair[1]: i + 1 for i, pair in enumerate(line.words)}
    if lo in starts and hi in ends and starts[lo] < ends[hi]:
        return starts[lo], ends[hi]
    return None


def phrase_geometry(raw, lines, marked):
    rows = []
    compatible = {
        "publisher_token_one_inclusive": [],
        "documented_character_zero_half_open": [],
    }
    for line in annotation_lines(raw):
        fields = line.split("\t", 3)
        require(len(fields) in (3, 4) and all(re.fullmatch(r"[0-9]{1,8}", field) for field in fields[:3]),
                "phrase_field_schema")
        sentence, start, end = map(int, fields[:3])
        index = sentence - 1
        require(index in marked and start <= end, "phrase_sentence_or_span")
        surface = squash(fields[3]) if len(fields) == 4 else None
        require(surface is None or surface, "empty_phrase_surface")
        native = lines[index]
        token_span = (start - 1, end) if 1 <= start <= end <= len(native.words) else None
        char_span = character_tokens(native, start, end) if surface is not None else None
        for profile, span in zip(compatible, (token_span, char_span)):
            if span is not None and (surface is None or squash(native.span(*span)) == surface):
                compatible[profile].append((index, span))
        rows.append((sentence, start, end, surface))
    require(rows, "empty_phrase_annotations")
    profiles = [(name, spans) for name, spans in compatible.items() if len(spans) == len(rows)]
    require(profiles, "phrase_convention_unresolved")
    require(len(profiles) == 1 or profiles[0][1] == profiles[1][1], "phrase_convention_ambiguous")
    profile, spans = profiles[0]
    by_sentence = defaultdict(set)
    for index, span in spans:
        by_sentence[index].add(span)
    return profile, by_sentence, len(rows)


def flat_statements(raw):
    rows = {}
    for ordinal, line in enumerate(annotation_lines(raw)):
        require(line.startswith("(") and line.endswith(")"), "flat_statement_envelope")
        triple = tuple(squash(value) for value in line[1:-1].split("||"))
        require(len(triple) == 3 and all(triple), "flat_statement_arity")
        rows.setdefault(triple, ordinal)
    require(rows, "empty_statement_table")
    return rows


def unit_edges(raw):
    obj = strict_json(raw)
    edges = []

    def objects(value):
        if isinstance(value, str):
            require(squash(value), "empty_graph_object")
            return [(value, {}, None)]
        if isinstance(value, dict):
            require(all(isinstance(v, dict) for v in value.values()), "graph_object_dictionary_shape")
            return [(name, nested, None) for name, nested in value.items()]
        require(isinstance(value, list) and value, "graph_object_list_shape")
        if len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], dict):
            return [(value[0], value[1], value[1].get("from sentence"))]
        return [item for entry in value for item in objects(entry)]

    def visit(node, subject, path, depth):
        require(isinstance(node, dict) and depth <= 40, "graph_node_shape")
        children = [(predicate, *edge) for predicate, value in node.items() if predicate != "from sentence"
                    for edge in objects(value)]
        source = node.get("from sentence") if len(children) == 1 else None
        for ordinal, (predicate, tail, next_node, direct) in enumerate(children):
            require(all(isinstance(v, str) and squash(v) for v in (subject, predicate, tail)), "empty_graph_role")
            if next_node.keys() <= {"from sentence"}:
                direct = next_node.get("from sentence", direct)
            witness = direct if source is None else source if direct is None or direct == source else None
            branch = (*path, ordinal)
            edges.append((tuple(map(squash, (subject, predicate, tail))), witness, branch))
            visit(next_node, tail, branch, depth + 1)

    visit(obj, "Contribution", (), 0)
    require(edges, "empty_information_unit")
    return edges


def quantity(role, raw):
    if role not in {"learning_rate", "dropout"}:
        if INTEGER.fullmatch(raw) and int(raw) > 0:
            return Fraction(int(raw)), "integer_width" if role in {"hidden_size", "embedding_width"} else "integer_count", "bare"
        return None
    spelling = SCALAR.fullmatch(raw)
    if not spelling or sum(c in "0123456789" for c in raw) > 32:
        return None
    exponent = int(spelling.group("exponent") or "0")
    if not -20 <= exponent <= 20:
        return None
    percent = spelling.group("percent")
    if percent and role != "dropout":
        return None
    value = Fraction(raw.rstrip("% ").lower())
    value /= 100 if percent else 1
    if value > 1 or (role == "learning_rate" and value == 0):
        return None
    return value, "exact_scalar", "percent" if percent else "bare"


def unit_witnesses(directory, unit, raw_graph, raw_flat, lines, marked, phrases, stats, rejected, values, ambiguous):
    graph = unit_edges(raw_graph)
    flat = flat_statements(raw_flat)
    graph_rows = {triple for triple, _, _ in graph}
    stats["flat_statements"] += len(flat)
    stats["graph_statements"] += len(graph)
    witnesses = []
    for triple in sorted(set(flat) | graph_rows):
        role = ROLE.get(term(triple[0]))
        if role is None:
            continue
        stats["recognized_statements"] += 1
        parsed = quantity(role, triple[2])
        if triple not in graph_rows or triple not in flat:
            ambiguous.add(role)
            rejected["graph_flat_disagreement"] += 1
        if parsed is None or term(triple[1]) not in PREDICATES:
            ambiguous.add(role)
            rejected["ambiguous_or_untyped_assignment"] += 1
        else:
            values[role].add(parsed[0])
    for triple, text, branch in graph:
        role = ROLE.get(term(triple[0]))
        predicate = term(triple[1])
        if role is None or triple not in flat or predicate not in PREDICATES:
            continue
        parsed = quantity(role, triple[2])
        if parsed is None:
            continue
        if not isinstance(text, str) or not squash(text) or len(text.splitlines()) != 1:
            rejected["missing_unique_leaf_witness"] += 1
            continue
        matches = [j for j, line in enumerate(lines) if squash(line.text) == squash(text)]
        if len(matches) != 1 or matches[0] not in marked:
            rejected["unmapped_or_repeated_evidence_line"] += 1
            continue
        index = matches[0]
        line = lines[index]
        groups = [[span for span in sorted(phrases.get(index, ())) if squash(line.span(*span)) == surface]
                  for surface in triple]
        if not all(len(group) == 1 for group in groups):
            rejected["nonunique_exact_spans"] += 1
            continue
        spans = tuple(group[0] for group in groups)
        order = tuple(sorted(range(3), key=lambda i: spans[i]))
        if any(spans[a][1] > spans[b][0] for a, b in zip(order, order[1:])):
            rejected["overlapping_exact_spans"] += 1
            continue
        object_start, object_end = spans[2]
        outside = line.text[:line.words[object_start][0]] + " " + line.text[line.words[object_end - 1][1]:]
        if UNSAFE_WITNESS.search(term(outside)):
            rejected["competing_or_unclear_scope"] += 1
            ambiguous.add(role)
            continue
        if re.search(r"[0-9]", outside):
            rejected["additional_numeric_literal"] += 1
            continue
        stats["exact_graph_witnesses"] += 1
        witnesses.append(Witness(directory, unit, role, predicate, *parsed, index, spans,
                                 tuple(line.byte_span(*p) for p in spans), order, branch, flat[triple]))
    return witnesses


def paper_geometry(parts):
    lines = source_lines(parts["native"])
    marked = sentence_indices(parts["sentences"], lines)
    profile, phrases, phrase_count = phrase_geometry(parts["entities"], lines, marked)
    return lines, marked, profile, phrases, phrase_count


def paper(directory, parts, geometry, stats, rejected):
    lines, marked, phrases, phrase_count = geometry
    stats["native_lines"] += len(lines)
    stats["marked_sentences"] += len(marked)
    stats["phrase_rows"] += phrase_count
    values = defaultdict(set)
    ambiguous = set()
    all_witnesses = []
    for unit in UNITS:
        if unit not in parts["units"]:
            continue
        raw_graph, raw_flat = parts["units"][unit]
        stats["primary_units"] += 1
        all_witnesses.extend(unit_witnesses(directory, unit, raw_graph, raw_flat, lines, marked, phrases,
                                             stats, rejected, values, ambiguous))
    witnesses = defaultdict(list)
    for item in all_witnesses:
        witnesses[item.role].append(item)
    picked = []
    for role, magnitudes in values.items():
        if len(magnitudes) != 1:
            rejected["conflicting_paper_role"] += 1
            continue
        if role in ambiguous:
            rejected["unresolved_paper_role"] += 1
            continue
        stats["singleton_addresses"] += 1
        if witnesses[role]:
            stats["witnessed_singletons"] += 1
            picked.append(min(witnesses[role], key=Witness.first))
    return picked


def aliases(rows, namespaces):
    require(isinstance(rows, list), "identity_aliases_schema")
    keys = []
    for item in rows:
        require(isinstance(item, list) and len(item) == 2 and all(isinstance(v, str) for v in item),
                "identity_alias_schema")
        name, value = item
        require(name in namespaces and namespaces[name].fullmatch(value)
                and (name != "doi" or value == value.casefold()), "identity_alias_value")
        keys.append((name, value))
    require(len(set(keys)) == len(keys), "duplicate_typed_alias")
    return set(keys)


def owner_json(path, pin, cap):
    raw = read_private_path(path, cap)
    require(valid_sha(pin) and digest(raw) == pin, "identity_authority_digest")
    return strict_json(raw)


def identities(obj, authority):
    require(isinstance(obj, dict) and set(obj) == {"study", "protocol_sha256", "lock_sha256", "sources", "papers"}
            and obj["study"] == STUDY + "-work-identities-v1" and obj["protocol_sha256"] == authority.protocol_sha256
            and obj["lock_sha256"] == authority.lock_sha256 and isinstance(obj["sources"], dict)
            and bool(obj["sources"]) and all(valid_sha(v) for v in obj["sources"].values())
            and isinstance(obj["papers"], dict) and set(obj["papers"]) == set(authority.papers),
            "work_identity_envelope")
    checked = {}
    for directory, row in obj["papers"].items():
        require(isinstance(row, dict) and set(row) == {"status", "rights", "canonical", "aliases", "title", "metadata_sha256"}
                and row["status"] in {"resolved", "unavailable", "conflict"}
                and row["rights"] in {"admitted", "unavailable"}, "work_identity_row")
        keys = aliases(row["aliases"], PUBLICATION_NS)
        _, namespace, hint = authority.papers[directory]
        if row["status"] == "resolved":
            canon = aliases([row["canonical"]], PUBLICATION_NS)
            require(canon <= keys and (namespace, hint) in keys and row["metadata_sha256"] in obj["sources"].values()
                    and isinstance(row["title"], str) and bool(identity_words(row["title"])), "unproved_work_crosswalk")
        else:
            require(row["canonical"] is None and row["rights"] == "unavailable", "unresolved_work_claim")
            require(row["metadata_sha256"] is None or row["metadata_sha256"] in obj["sources"].values(),
                    "unresolved_work_authority")
        require(row["title"] is None or (isinstance(row["title"], str) and bool(identity_words(row["title"]))),
                "invalid_work_title")
        checked[directory] = row
    by_alias = defaultdict(set)
    for row in checked.values():
        if row["status"] == "resolved":
            for alias in aliases(row["aliases"], PUBLICATION_NS):
                by_alias[alias].add(tuple(row["canonical"]))
    require(all(len(canonical_ids) == 1 for canonical_ids in by_alias.values()), "conflicting_authority_alias_claim")
    return checked


def hash_list(values):
    require(isinstance(values, list) and all(valid_sha(value) for value in values)
            and values == sorted(set(values)), "history_fingerprint_schema")
    return values


def history(obj, authority, snapshot_pin):
    require(isinstance(obj, dict) and set(obj) == {"study", "protocol_sha256", "snapshot_sha256", "normalizer", "roles"}
            and obj["study"] == STUDY + "-history-projection-v1"
            and obj["protocol_sha256"] == authority.protocol_sha256 and obj["snapshot_sha256"] == snapshot_pin
            and obj["normalizer"] == NORMALIZER and isinstance(obj["roles"], dict)
            and set(obj["roles"]) == MANDATORY | OPTIONAL, "history_envelope")
    for role, record in obj["roles"].items():
        require(isinstance(record, dict) and set(record) == {"status", "source_pins", "coverage", "rows"}
                and record["status"] in {"available", "partial", "missing"}
                and isinstance(record["source_pins"], list) and all(valid_sha(p) for p in record["source_pins"])
                and isinstance(record["coverage"], dict) and set(record["coverage"]) == set(TYPES)
                and all(value in {"available", "missing", "inapplicable"} for value in record["coverage"].values())
                and isinstance(record["rows"], list), "history_role_shape")
        if record["status"] == "missing":
            require(not record["rows"] and not record["source_pins"] and "available" not in record["coverage"].values(),
                    "unavailable_history_cannot_claim_coverage")
        else:
            require(record["rows"] and record["source_pins"] and "available" in record["coverage"].values(),
                    "history_scope_without_identity")
        if role in HISTORICAL_MINIMUM and record["status"] == "available":
            require(len(record["rows"]) >= HISTORICAL_MINIMUM[role], "mandatory_history_denominator")
        seen_rows = set()
        for row in record["rows"]:
            require(isinstance(row, dict) and set(row) == set(TYPES) and any(row.values()), "history_row_shape")
            for kind in TYPES:
                require(not row[kind] or record["coverage"][kind] == "available", "history_namespace_not_admitted")
            aliases(row["stable_id"], HISTORICAL_NS)
            for kind in TYPES[1:]:
                hash_list(row[kind])
            row_pin = digest(canonical(row))
            require(row_pin not in seen_rows, "duplicate_projected_history_row")
            seen_rows.add(row_pin)
    return obj["roles"]


def native_keys(row, raw):
    keys = {("stable_id", pair) for pair in aliases(row["aliases"], PUBLICATION_NS)}
    if row["title"] is not None:
        keys.add(("title", fingerprint(identity_words(row["title"]))))
    words = identity_words(raw.decode("utf-8", "strict"))
    if words:
        keys.add(("ordered_body", fingerprint(words)))
        keys.update(("passage24", fingerprint(words[i:i + 24])) for i in range(len(words) - 23))
    return keys


def source_components(work_rows, parts, histories):
    roots = {}
    registry = {}
    direct_hits = defaultdict(set)
    current = {}

    def find(node):
        while node != roots[node]:
            roots[node] = roots[roots[node]]
            node = roots[node]
        return node

    def add(node, keys):
        roots[node] = node
        for key in keys:
            if key in registry:
                roots[find(node)] = find(registry[key])
            else:
                registry[key] = node

    for directory in sorted(work_rows):
        keys = native_keys(work_rows[directory], parts[directory]["native"])
        add(("native", directory), keys)
        current[directory] = keys
    historical_roots = []
    seen = defaultdict(set)
    for role, record in sorted(histories.items()):
        for number, row in enumerate(record["rows"]):
            node = ("history", role, number)
            keys = {("stable_id", key) for key in aliases(row["stable_id"], HISTORICAL_NS)}
            keys.update((kind, value) for kind in TYPES[1:] for value in row[kind])
            for key in keys:
                seen[key].add(role)
            add(node, keys)
            historical_roots.append(node)
    for directory, keys in current.items():
        for key in keys:
            for role in seen.get(key, ()):
                direct_hits[directory].add((role, key[0]))
    old_roots = {find(node) for node in historical_roots}
    component = {d: find(("native", d)) for d in work_rows}
    excluded = {d for d, root in component.items() if root in old_roots}
    direct_role_type = Counter(pair for hits in direct_hits.values() for pair in hits)
    return component, excluded, {
        "components": len(set(component.values())),
        "prior_direct_papers": len(direct_hits),
        "prior_transitive_additional_papers": len(excluded) - len(direct_hits),
        "prior_excluded_components": len({component[d] for d in excluded}),
        "direct_histories_by_type": {
            role: {kind: direct_role_type[role, kind] for kind in TYPES} for role in sorted(histories)
        },
    }


def triad_capacity(items):
    counts = Counter(item.value for item in items)
    maximum = len(items) // 3
    count = next(t for t in range(maximum, -1, -1) if sum(min(n, t) for n in counts.values()) >= 3 * t)
    if not count:
        return 0
    used = Counter()
    bins = [[] for _ in range(count)]
    seat = 0
    for item in sorted(items, key=lambda row: (row.value, row.directory)):
        if used[item.value] < count and seat < 3 * count:
            bins[seat % count].append(item)
            used[item.value] += 1
            seat += 1
    require(all(len(bin_) == len({item.value for item in bin_}) == 3 for bin_ in bins)
            and len({item.directory for bin_ in bins for item in bin_}) == 3 * count, "capacity_witness_failure")
    return count


def candidate_rank(item, work):
    body = json.dumps([work["canonical"], item.role, item.unit, item.sentence + 1, *item.spans],
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256(b"kam-ncg-train-source:one-per-component:v1:" + body).digest(), body


def assemble(authority, payloads):
    parts = {directory: {"units": {}} for directory in authority.papers}
    for leaf in authority.leaves:
        pieces = leaf.path.split("/")
        directory = "/".join(pieces[:2])
        group = parts[directory]
        data = payloads[leaf.path]
        if leaf.kind in {"native_stanza", "sentences", "entities"}:
            group["native" if leaf.kind == "native_stanza" else leaf.kind] = data
        elif pieces[-1].rsplit(".", 1)[0] in UNITS:
            unit = pieces[-1].rsplit(".", 1)[0]
            entry = group["units"].setdefault(unit, [None, None])
            entry[0 if leaf.kind == "info_units" else 1] = data
    require(all(all(data is not None for data in pair) for part in parts.values() for pair in part["units"].values()),
            "missing_primary_unit_counterpart")
    return parts


def census(parts, *, work_rows=None, histories=None, syntax_only=False):
    stats = Counter()
    rejected = Counter()
    profiles = Counter()
    syntax_stops = Counter()
    excluded_coordinates = Counter()
    geometry = {}
    for directory, values in sorted(parts.items()):
        try:
            lines, marked, profile, phrases, phrase_count = paper_geometry(values)
            profiles[profile] += 1
            geometry[directory] = lines, marked, phrases, phrase_count
        except SourceStop as exc:
            excluded_coordinates[str(exc)] += 1
        if directory in geometry:
            try:
                for raw_graph, raw_flat in values["units"].values():
                    unit_edges(raw_graph)
                    flat_statements(raw_flat)
            except SourceStop as exc:
                syntax_stops[str(exc)] += 1
                profiles[profile] -= 1
    safe = {
        "papers": len(parts), "syntax_pass_papers": sum(profiles.values()), "observed_offset_profiles": dict(profiles),
        "syntax_stop_by_reason": dict(syntax_stops), "syntax_only": syntax_only,
        "paper_coordinate_exclusions_by_reason": dict(excluded_coordinates),
        "no_cases_exported": True, "model_executed": False,
    }
    if syntax_stops or not geometry or syntax_only:
        safe.update({"advance": False, "stage": "syntax_only_or_format_stop", "source_capacity_reported": False})
        return safe
    require(work_rows is not None and histories is not None, "missing_work_or_history_authority")
    by_directory = {directory: paper(directory, parts[directory], values, stats, rejected)
                    for directory, values in sorted(geometry.items())}
    comps, excluded, scope = source_components(work_rows, parts, histories)
    ready = {d for d, item in work_rows.items() if item["status"] == "resolved" and item["rights"] == "admitted"}
    grouped = defaultdict(list)
    for directory in sorted(ready - excluded):
        grouped[comps[directory]].extend(by_directory.get(directory, ()))
    chosen = [min(items, key=lambda item: candidate_rank(item, work_rows[item.directory]))
              for items in grouped.values() if items]
    buckets = defaultdict(list)
    for item in chosen:
        buckets[item.signature()].append(item)
    by_role = Counter({role: 0 for role in ROLE.values()})
    for key, members in buckets.items():
        by_role[key[1]] += triad_capacity(members)
    total = sum(by_role.values())
    passing_roles = sum(count >= 8 for count in by_role.values())
    mandatory_missing = sorted(role for role in MANDATORY if histories[role]["status"] != "available")
    stop_reasons = []
    if mandatory_missing:
        stop_reasons.append("mandatory_history_unavailable")
    if total < 24:
        stop_reasons.append("triad_capacity_below_24")
    if passing_roles < 2:
        stop_reasons.append("fewer_than_two_roles_reach_8")
    safe.update({
        "stage": "structural_capacity", "source_capacity_reported": True, "advance": not stop_reasons,
        "capacity_conditional_on_named_history": True, "stop_reasons": stop_reasons,
        "paper_crosswalk_status": dict(Counter(item["status"] for item in work_rows.values())),
        "paper_rights_status": dict(Counter(item["rights"] for item in work_rows.values())),
        "history_roles": {role: {"status": rec["status"], "source_pins": rec["source_pins"],
                                 "coverage": rec["coverage"], "rows": len(rec["rows"])}
                          for role, rec in sorted(histories.items())},
        "mandatory_history_unavailable": mandatory_missing, **scope, "witness_stats": dict(stats),
        "rejections_by_reason": dict(rejected), "resolved_rights_admitted_unreserved": len(ready - excluded),
        "singletons_selected_by_component": len(chosen), "triad_capacity": total,
        "components_represented_at_capacity": 3 * total, "triads_by_role": dict(by_role), "passing_roles": passing_roles,
    })
    return safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--rights", type=Path, required=True)
    parser.add_argument("--rights-sha256", required=True)
    parser.add_argument("--owner-root", type=Path, required=True)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--identities", type=Path)
    parser.add_argument("--identities-sha256")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--history-sha256")
    parser.add_argument("--syntax-only", action="store_true")
    args = parser.parse_args()
    try:
        authority = source_authority(args.metadata, args.protocol, args.protocol_sha256, args.lock_sha256)
        rights_pin = admit_rights(args.rights, args.rights_sha256, authority)
        work_rows = histories = None
        if not args.syntax_only:
            require(args.identities is not None and args.history is not None, "missing_work_or_history_authority")
            work_rows = identities(owner_json(args.identities, args.identities_sha256, 2_000_000), authority)
            histories = history(owner_json(args.history, args.history_sha256, 256_000_000), authority, args.snapshot_sha256)
        payloads = verified_snapshot(args.owner_root, authority, rights_pin, args.snapshot_sha256)
        result = census(assemble(authority, payloads), work_rows=work_rows, histories=histories, syntax_only=args.syntax_only)
        result.update({
            "study": STUDY + "-census-v1", "protocol_sha256": authority.protocol_sha256,
            "lock_sha256": authority.lock_sha256, "allowlist_sha256": authority.allowlist_sha256,
            "papers_sha256": authority.papers_sha256, "rights_sha256": rights_pin,
            "snapshot_sha256": args.snapshot_sha256, "identities_sha256": args.identities_sha256,
            "history_sha256": args.history_sha256, "normalizer": NORMALIZER,
            "census_code_sha256": digest(Path(__file__).read_bytes()),
            "acquisition_code_sha256": digest(Path(__file__).with_name("acquire_ncg.py").read_bytes()),
        })
        print(canonical(result).decode("ascii"), end="")
    except SourceStop as exc:
        parser.exit(2, f"NCG census stopped ({exc}).\n")
    except (OSError, UnicodeError):
        parser.exit(2, "NCG census stopped (owner storage or source UTF-8).\n")


if __name__ == "__main__":
    main()
