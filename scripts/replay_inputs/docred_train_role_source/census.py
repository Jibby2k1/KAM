#!/usr/bin/env python3
"""Count source-verified DocRED training witnesses without releasing documents."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from unicodedata import normalize


BASE = Path(__file__).resolve().parent
QID = re.compile(r"Q[1-9]\d*\Z")
LINK_KEYS = ("qid", "wikidata_id", "kb_id")


def need(test, reason):
    if not test:
        raise ValueError(reason)


def canonical(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def dig(raw):
    return sha256(raw).hexdigest()


def read(path, expected=None, size=None):
    raw = path.read_bytes()
    need(expected is None or dig(raw) == expected, "source hash mismatch")
    need(size is None or len(raw) == size, "source size mismatch")
    return raw


def verified_pair(private, params, name, expected_size):
    direct = read(private / name, size=expected_size)
    entry = params["hub_files"][name + ".gz"]
    mirror = read(private / (name + ".gz"), entry["sha256"], entry["bytes"])
    with GzipFile(fileobj=BytesIO(mirror)) as zipped:
        decoded = zipped.read(expected_size + 1000001)
    need(len(decoded) <= expected_size + 1000000, "expanded verified source exceeded ceiling")
    data = json.loads(direct)
    exact = decoded == direct
    if not exact:
        need(json.loads(decoded) == data, "the two official transports disagree on training bytes and parsed values")
    return data, {
        "author_bytes": len(direct), "author_sha256": dig(direct),
        "archive_bytes": len(mirror), "archive_sha256": dig(mirror),
        "same_decompressed_bytes": exact, "same_parsed_source_order_and_values": True,
    }


def compact(text):
    return "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())


def words(tokens):
    return tuple(word for token in tokens if (word := compact(token)))


def sentence_key(tokens):
    joined = "".join(words(tokens))
    return dig(joined.encode()) if joined else ""


def normalized_names(texts):
    return frozenset(n for text in texts if (n := compact(text)))


def link_ids(mentions):
    return frozenset(r[key] for r in mentions for key in LINK_KEYS
                     if isinstance(r.get(key), str) and QID.fullmatch(r[key]))


def fewrel_index(raw):
    data = json.loads(raw)
    sent, names, ids = set(), set(), set()
    rows = 0
    for entries in data.values():
        for row in entries:
            tokens = row["tokens"]
            rows += 1
            sent.add(sentence_key(tokens))
            for surface, identity, spans in (row["h"], row["t"]):
                need(isinstance(surface, str) and QID.fullmatch(identity), "unexpected FewRel identity representation")
                ids.add(identity)
                names.update(normalized_names([surface] + [" ".join(tokens[i] for i in span) for span in spans]))
    sent.discard("")
    return sent, names, ids, rows


def spans_and_aliases(cluster, sents):
    aliases = []
    by_sentence = defaultdict(list)
    for mention in cluster:
        i, pos, name = (mention[k] for k in ("sent_id", "pos", "name"))
        if (type(i) is not int or i < 0 or i >= len(sents) or not isinstance(pos, list)
                or len(pos) != 2 or any(type(v) is not int for v in pos)
                or not (0 <= pos[0] < pos[1] <= len(sents[i])) or not isinstance(name, str)):
            return None, frozenset()
        a, b = pos
        by_sentence[i].append((a, b, name))
        aliases.extend((name, " ".join(sents[i][a:b])))
    return by_sentence, normalized_names(aliases)


def has_repeated_alias(tokens, aliases, start, stop):
    lower = [compact(token) for token in tokens]
    # Scan all contiguous strings that could equal a known alias. A shorter
    # alias contained inside its own annotated span is harmless.
    longest = max(map(len, aliases))
    for i, token in enumerate(lower):
        if not token:
            continue
        parsed = ""
        for j in range(i, len(lower)):
            if not lower[j]:
                continue
            parsed += lower[j]
            if len(parsed) > longest:
                break
            if parsed in aliases and (i < start or j >= stop):
                return True
    return False


def witness(sents, evidence, a, b, a_aliases, b_aliases):
    s = sents[evidence]
    left, right = a.get(evidence, ()), b.get(evidence, ())
    if len(left) != 1 or len(right) != 1:
        return "endpoints_not_single_mentions_in_evidence", None
    (x, y, a_name), = left
    (u, v, b_name), = right
    if not (y <= u or v <= x):
        return "intersecting_evidence_mentions", None
    rendered = (compact(" ".join(s[x:y])), compact(" ".join(s[u:v])))
    if not all(rendered) or rendered != (compact(a_name), compact(b_name)):
        return "nonexact_rendered_span", None
    if has_repeated_alias(s, a_aliases, x, y) or has_repeated_alias(s, b_aliases, u, v):
        return "extra_visible_endpoint_surface", None
    order = int(x > u)
    widths = (y - x, v - u)
    return "accepted_witness", (order, widths[::-1] if order else widths, rendered)


@dataclass(frozen=True)
class Row:
    order: int
    position_widths: tuple
    representative_keys: frozenset
    keys: frozenset
    ordering: str


def inspect(training, known, definitions):
    fewrel_sent, fewrel_names, fewrel_ids, _ = known
    per_property = {p: Counter() for p in definitions}
    pool = {p: [] for p in definitions}
    overview = Counter()
    for offset, doc in enumerate(training):
        sents, vertices, labels, title = (doc[k] for k in ("sents", "vertexSet", "labels", "title"))
        need(isinstance(title, str) and compact(title) and all(isinstance(s, list) for s in sents),
             "unexpected original training schema")
        overview["positive_relations_all_types"] += len(labels)
        annotations = {(edge["r"], edge["h"], edge["t"]) for edge in labels}
        overview["entity_clusters"] += len(vertices)
        overview["entity_clusters_with_explicit_wikidata_id"] += sum(bool(link_ids(c)) for c in vertices)
        if not any(edge["r"] in definitions for edge in labels):
            continue
        fingerprints = [sentence_key(s) for s in sents]
        source_overlap = any(fp in fewrel_sent for fp in fingerprints)
        overview["relevant_articles_exact_any_sentence_overlap"] += source_overlap
        overview["articles_with_registered_positive"] += 1
        title_key = dig(compact(title).encode())
        doc_key = dig(canonical(fingerprints))
        for edge in labels:
            p, h, t = (edge[k] for k in ("r", "h", "t"))
            if p not in definitions:
                continue
            status = per_property[p]
            status["original_positives"] += 1
            need(all(type(i) is int and 0 <= i < len(vertices) for i in (h, t)),
                 "label vertex is not document-local")
            if h == t:
                status["same_document_entity"] += 1
                continue
            if (p, t, h) in annotations:
                status["reversed_positive_also_annotated"] += 1
                continue
            head, tail = vertices[h], vertices[t]
            if ({m["type"] for m in head} != {definitions[p]}
                    or {m["type"] for m in tail} != {definitions[p]}):
                status["not_same_registered_endpoint_type"] += 1
                continue
            status["same_registered_type"] += 1
            evidence = edge.get("evidence", [])
            if not evidence:
                status["no_publisher_evidence"] += 1
                continue
            if not isinstance(evidence, list) or any(type(i) is not int or not 0 <= i < len(sents) for i in evidence):
                status["invalid_publisher_evidence"] += 1
                continue
            evidence = sorted(set(evidence))
            a, an = spans_and_aliases(head, sents)
            b, bn = spans_and_aliases(tail, sents)
            if not an or not bn or an & bn:
                status["empty_or_equal_endpoint_surface"] += 1
                continue
            if len(evidence) != 1:
                status["multi_evidence"] += 1
                if any(witness(sents, ix, a, b, an, bn)[1] for ix in evidence):
                    status["multi_evidence_with_eligible_co_mention"] += 1
                continue
            i, = evidence
            category, geometry = witness(sents, i, a, b, an, bn)
            status[category] += 1
            if geometry is None:
                continue
            aid, bid = link_ids(head), link_ids(tail)
            if aid & bid:
                status["same_explicit_linked_identity"] += 1
                continue
            surface_overlap = bool((an | bn) & fewrel_names)
            identity_overlap = bool((aid | bid) & fewrel_ids)
            status["exact_fewrel_any_article_sentence_overlap"] += source_overlap
            status["exact_fewrel_endpoint_surface_overlap"] += surface_overlap
            status["exact_fewrel_linked_id_overlap"] += identity_overlap
            if source_overlap or surface_overlap or identity_overlap:
                status["any_fewrel_overlap_excluded"] += 1
                continue
            status["primary_eligible"] += 1
            order, widths, rendered = geometry
            keyset = frozenset(
                [("article", title_key), ("document", doc_key), ("witness", fingerprints[i])]
                + [("entity-name", dig(name.encode())) for name in an | bn]
                + [("entity-qid", qid) for qid in aid | bid]
            )
            pool[p].append(Row(order, widths, frozenset(dig(x.encode()) for x in rendered), keyset,
                               dig(canonical(["docred-source-census-v1", p, offset, h, t, i, fingerprints[i]]))))
    return pool, per_property, dict(overview)


def upper_bound(rows, equal_width=False):
    articles = lambda entries: {key for r in entries for kind, key in r.keys if kind == "article"}
    if equal_width:
        bins = defaultdict(list)
        for r in rows:
            bins[r.position_widths].append(r)
        positional = sum(min(len(articles([r for r in entries if r.order == order])) for order in (0, 1))
                         for entries in bins.values())
    else:
        positional = min(len(articles([r for r in rows if r.order == order])) for order in (0, 1))
    are_distinct = len(articles(rows)) // 2
    witness_distinct = len({key for row in rows for kind, key in row.keys if kind == "witness"}) // 2
    entity_distinct = len(set().union(*(r.representative_keys for r in rows))) // 4
    return min(positional, are_distinct, witness_distinct, entity_distinct)


def pack(pools, equal_width=False):
    reduced = {p: [r for r in rows if not equal_width or r.position_widths[0] == r.position_widths[1]]
               for p, rows in pools.items()}
    ordered = {
        p: [sorted((r for r in pool if r.order == k), key=lambda r: r.ordering) for k in (0, 1)]
        for p, pool in reduced.items()
    }
    selected = {p: [] for p in pools}
    used = set()
    active = tuple(ordered)
    while active:
        again = []
        for p in active:
            first, second = ordered[p]
            eligible = ((a, b) for a in first if not a.keys & used for b in second
                        if not b.keys & (used | a.keys) and (not equal_width or a.position_widths == b.position_widths))
            pair = next(eligible, None)
            if pair is not None:
                selected[p].append(pair)
                used.update(pair[0].keys, pair[1].keys)
                again.append(p)
        active = again
    records = [row for entries in selected.values() for pair in entries for row in pair]
    need(sum(len(r.keys) for r in records) == len(used), "selected witnesses reuse an article or endpoint")
    bound = {p: upper_bound(rows, equal_width) for p, rows in reduced.items()}
    need(all(len(selected[p]) <= bound[p] for p in pools), "lower witness violates cardinality upper bound")
    return selected, bound


def fixture():
    need(all(QID.fullmatch(q) for q in ("Q1", "Q9", "Q12"))
         and not any(QID.fullmatch(q) for q in ("Q0", "Q01", "P1")),
         "valid positive Wikidata item identifiers changed")
    chosen = {"P22": "PER"}
    doc = {"title": "First article", "sents": [["Arbor", "was", "the", "parent", "of", "Brook"]], "labels": [
        {"r": "P22", "h": 1, "t": 0, "evidence": [0]}], "vertexSet": [
        [{"name": "Arbor", "pos": [0, 1], "sent_id": 0, "type": "PER"}],
        [{"name": "Brook", "pos": [5, 6], "sent_id": 0, "type": "PER"}]]}
    other = {"title": "Second article", "sents": [["Cedar", "has", "the", "parent", "called", "Drift"]], "labels": [
        {"r": "P22", "h": 0, "t": 1, "evidence": [0]}], "vertexSet": [
        [{"name": "Cedar", "pos": [0, 1], "sent_id": 0, "type": "PER"}],
        [{"name": "Drift", "pos": [5, 6], "sent_id": 0, "type": "PER"}]]}
    pool, stats, _ = inspect([doc, other], (set(), set(), set(), 0), chosen)
    pair, bound = pack(pool, equal_width=True)
    need(len(pair["P22"]) == bound["P22"] == 1 and stats["P22"]["primary_eligible"] == 2,
         "matched source fixture changed")
    pool, stats, _ = inspect([doc, other], (set(), {"cedar"}, set(), 1), chosen)
    need(not pack(pool)[0]["P22"] and stats["P22"]["exact_fewrel_endpoint_surface_overlap"] == 1,
         "known-identity exclusion failed")
    print("Generated equal-type, opposite-order, unique-entity and FewRel overlap fixtures passed.")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--fewrel-training", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    lock_raw = read(BASE / "execution-lock.json")
    lock = json.loads(lock_raw)
    for name, expected in lock["files"].items():
        read(BASE / name, expected)
    fixture()
    if args.fixture:
        return
    need(args.source and args.fewrel_training and args.output and not args.output.exists(),
         "supply the four verified source files, prior FewRel training file and fresh output")
    plan = json.loads(read(BASE / "protocol.json"))
    params = plan["source"]
    for name, expected in params["preflight_metadata_sha256"].items():
        read(args.source / name, expected)
    glossary, glossary_receipt = verified_pair(args.source, params, "rel_info.json", params["direct_relations_bytes"])
    training, receipt = verified_pair(args.source, params, "train_annotated.json", params["direct_train_bytes"])
    charged = sum(x["author_bytes"] + x["archive_bytes"] for x in (receipt, glossary_receipt))
    need(len(training) == 3053 and charged <= params["payload_total_ceiling_bytes"], "training source size changed")
    known = fewrel_index(read(args.fewrel_training, params["fewrel_comparator"]["official_training_sha256"]))
    specs = plan["families"]
    types = {p: row["endpoint_type"] for row in specs.values() for p in row["relations"]}
    pool, stats, overview = inspect(training, known, types)
    selected, bounds = pack(pool)
    by_width, width_bounds = pack(pool, equal_width=True)
    report = {}
    for family, spec in specs.items():
        rows = {}
        for p in spec["relations"]:
            paper_name = glossary.get(p)
            if paper_name is not None:
                need(isinstance(paper_name, str), "glossary relation label changed")
            rows[p] = {
                "official_property_label": paper_name, "publisher_metadata_present": paper_name is not None,
                "criteria_counts": dict(stats[p]),
                "eligible_head_first_head_later": [sum(row.order == k for row in pool[p]) for k in (0, 1)],
                "eligible_equal_width_head_first_head_later": [
                    sum(row.order == k and row.position_widths[0] == row.position_widths[1] for row in pool[p])
                    for k in (0, 1)],
                "globally_disjoint_constructed_pairs": len(selected[p]), "per_property_upper_bound": bounds[p],
                "width_matched_globally_disjoint_pairs": len(by_width[p]), "width_matched_upper_bound": width_bounds[p],
            }
        lower = sum(len(selected[p]) for p in rows)
        upper = min(sum(bounds[p] for p in rows), upper_bound([r for p in rows for r in pool[p]]))
        wide_lower = sum(len(by_width[p]) for p in rows)
        wide_upper = sum(width_bounds[p] for p in rows)
        need(lower <= upper and wide_lower <= wide_upper, "family capacity is inconsistent")
        report[family] = {
            "same_endpoint_ner_type": spec["endpoint_type"], "properties": rows,
            "constructible_global_pairs": lower, "certified_family_upper_bound": upper,
            "constructible_width_matched_global_pairs": wide_lower, "width_matched_family_upper_bound": wide_upper,
            "at_least_four_disjoint_pairs": lower >= 4,
            "certified_below_four_pairs": upper < 4,
        }
    total = sum(x["constructible_global_pairs"] for x in report.values())
    aggregate = {
        "execution_lock_sha256": dig(lock_raw), "training_documents": len(training), "source": receipt,
        "relation_glossary": glossary_receipt, "payload_bytes": charged,
        "dev_test_and_distant_payloads_opened": 0, "no_model_scores": True,
        "source_overview": overview, "families": report,
        "fewrel_comparator": {"training_rows": known[3], "unique_exact_sentences": len(known[0]),
                              "unique_normalized_endpoint_aliases": len(known[1]), "unique_known_ids": len(known[2])},
        "head_only_position_null": {"rows": total * 2, "fixed_side_correct": total,
                                    "strict_pairs": total, "fixed_side_strict_both_correct": 0},
        "endpoint_type_only_null": {"two_candidates_with_identical_type_in_every_row": total * 2,
                                    "uniform_tie_break_probability_correct": 0.5},
        "structural_capacity_gate": all(row["at_least_four_disjoint_pairs"] for row in report.values()),
        "semantic_witness_or_incomplete_label_review_done": False, "revised_train_acquired": False,
    }
    with args.output.open("x") as stream:
        json.dump(aggregate, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({"structural_capacity_gate": aggregate["structural_capacity_gate"],
                      "families": {name: row["constructible_global_pairs"] for name, row in report.items()},
                      "training_documents": len(training)}, sort_keys=True))


if __name__ == "__main__":
    main()
