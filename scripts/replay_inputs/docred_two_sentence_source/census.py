#!/usr/bin/env python3
"""Count disjoint opposite-order DocRED witnesses without writing row data."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read_verified(path, wanted):
    raw = path.read_bytes()
    require(digest(raw) == wanted, f"Locked input changed: {path.name}")
    return raw


def load_antecedent(directory, plan):
    locked = {name: read_verified(directory / name, expected)
              for name, expected in plan["antecedent"].items()}
    spec = importlib.util.spec_from_file_location("antecedent_docred_census", directory / "census.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module, json.loads(locked["protocol.json"]), json.loads(locked["aggregate.json"])


@dataclass(frozen=True)
class EvidenceRow:
    order: int
    position_widths: tuple
    keys: frozenset
    representative_keys: frozenset
    ordering: str
    sentence_distance: int
    co_mentions: int
    anchor_same_sentence: bool
    mention_counts_in_order: tuple


def outside_annotated_spans(tokens, aliases, positions, compact):
    words = [compact(token) for token in tokens]
    longest = max(map(len, aliases))
    for start, piece in enumerate(words):
        if not piece:
            continue
        parsed = ""
        for stop in range(start, len(words)):
            if not words[stop]:
                continue
            parsed += words[stop]
            if len(parsed) > longest:
                break
            if parsed in aliases and not any(a <= start and stop < b for a, b in positions):
                return True
    return False


def evidence_geometry(sents, indices, clusters, aliases, compact):
    visible = [[], []]
    co_mentions = 0
    for i in indices:
        tokens = sents[i]
        positions = [set() for _ in clusters]
        for endpoint, cluster in enumerate(clusters):
            for start, stop, name in cluster.get(i, []):
                actual = compact(" ".join(tokens[start:stop]))
                if not actual or actual != compact(name):
                    return "nonexact_rendered_whole_span", None
                positions[endpoint].add((start, stop))
        spans = sorted((start, stop, endpoint) for endpoint, group in enumerate(positions)
                       for start, stop in group)
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            return "intersecting_evidence_mentions", None
        for endpoint, group in enumerate(positions):
            visible[endpoint].extend((i, start, stop) for start, stop in sorted(group))
        co_mentions += all(positions)
        if any(outside_annotated_spans(tokens, names, group, compact)
               for names, group in zip(aliases, positions)):
            return "uncovered_exact_endpoint_alias", None
    if not all(visible):
        return "missing_annotated_endpoint_in_evidence", None
    head, tail = (spans[0] for spans in visible)
    order = int(head > tail)
    widths = (head[2] - head[1], tail[2] - tail[1])
    counts = tuple(map(len, visible))
    names = frozenset(digest(compact(" ".join(sents[i][start:stop])).encode())
                      for i, start, stop in (head, tail))
    require(len(names) == 2, "Whole endpoint anchors failed alias separation")
    return "accepted_evidence_geometry", {
        "order": order,
        "position_widths": widths[::-1] if order else widths,
        "representative_keys": names,
        "sentence_distance": indices[1] - indices[0],
        "co_mentions": co_mentions,
        "anchor_same_sentence": head[0] == tail[0],
        "mention_counts_in_order": counts[::-1] if order else counts,
    }


def inspect(source, training, known, expected_types, used_first):
    fewrel_sents, fewrel_names, fewrel_ids, _ = known
    pools = {prop: [] for prop in expected_types}
    stats = {prop: Counter() for prop in expected_types}
    annotated_depth = {prop: Counter() for prop in expected_types}
    for article, doc in enumerate(training):
        sents, vertices, labels, title = (doc[k] for k in ("sents", "vertexSet", "labels", "title"))
        annotations = {(edge["r"], edge["h"], edge["t"]) for edge in labels}
        relevant = [edge for edge in labels if edge["r"] in expected_types]
        if not relevant:
            continue
        fingerprints = [source.sentence_key(sentence) for sentence in sents]
        shared_fewrel_sentence = any(value in fewrel_sents for value in fingerprints)
        document = digest(source.canonical(fingerprints))
        normalized_title = digest(source.compact(title).encode())
        cache = {}
        for edge in relevant:
            prop, head, tail = (edge[k] for k in ("r", "h", "t"))
            counts = stats[prop]
            counts["original_positives"] += 1
            if head == tail:
                counts["same_document_entity"] += 1
                continue
            if (prop, tail, head) in annotations:
                counts["reversed_positive_also_annotated"] += 1
                continue
            endpoints = (vertices[head], vertices[tail])
            if any({m["type"] for m in cluster} != {expected_types[prop]} for cluster in endpoints):
                counts["not_same_registered_endpoint_type"] += 1
                continue
            counts["same_registered_type"] += 1
            evidence = edge.get("evidence", [])
            if not isinstance(evidence, list) or any(type(i) is not int or not 0 <= i < len(sents) for i in evidence):
                counts["invalid_publisher_evidence"] += 1
                continue
            indices = tuple(sorted(set(evidence)))
            annotated_depth[prop][len(indices)] += 1
            if len(indices) != 2:
                counts["not_exactly_two_evidence_sentences"] += 1
                continue
            counts["exactly_two_evidence_sentences"] += 1
            witness = tuple(fingerprints[i] for i in indices)
            if not all(witness) or witness[0] == witness[1]:
                counts["empty_or_duplicate_evidence_sentences"] += 1
                continue
            for endpoint in (head, tail):
                if endpoint not in cache:
                    cache[endpoint] = (*source.spans_and_aliases(vertices[endpoint], sents),
                                       source.link_ids(vertices[endpoint]))
            (ha, hn, hi), (ta, tn, ti) = (cache[head], cache[tail])
            if ha is None or ta is None or not hn or not tn or hn & tn:
                counts["invalid_or_ambiguous_endpoint_aliases"] += 1
                continue
            if hi & ti:
                counts["same_explicit_linked_identity"] += 1
                continue
            verdict, geometry = evidence_geometry(sents, indices, (ha, ta), (hn, tn), source.compact)
            counts[verdict] += 1
            if geometry is None:
                continue
            alias_overlap = bool((hn | tn) & fewrel_names)
            id_overlap = bool((hi | ti) & fewrel_ids)
            counts["exact_fewrel_any_article_sentence_overlap"] += shared_fewrel_sentence
            counts["exact_fewrel_endpoint_alias_overlap"] += alias_overlap
            counts["exact_fewrel_linked_id_overlap"] += id_overlap
            if shared_fewrel_sentence or alias_overlap or id_overlap:
                counts["any_fewrel_overlap_excluded"] += 1
                continue
            counts["eligible_before_first_census_exclusion"] += 1
            keys = frozenset([
                ("article", normalized_title), ("document", document),
                ("witness", witness[0]), ("witness", witness[1]),
                ("witness_pair", digest(source.canonical(witness))),
                *[("entity-name", digest(name.encode())) for name in hn | tn],
                *[("entity-qid", qid) for qid in hi | ti],
            ])
            overlap_kinds = {kind for kind, _ in keys & used_first}
            for kind in overlap_kinds:
                counts[f"first_census_{kind}_overlap"] += 1
            if overlap_kinds:
                counts["any_first_census_overlap_excluded"] += 1
                continue
            counts["primary_eligible"] += 1
            ordering = digest(source.canonical(["docred-two-publisher-evidence-sentences-v1",
                                                prop, article, head, tail, indices, witness]))
            pools[prop].append(EvidenceRow(keys=keys, ordering=ordering, **geometry))
    return pools, stats, annotated_depth


def keys_of(rows, kind):
    return {value for row in rows for key_kind, value in row.keys if key_kind == kind}


def cardinality_bound(rows, width_matched):
    groups = defaultdict(list)
    for row in rows:
        groups[row.position_widths if width_matched else None].append(row)
    side_bound = sum(min(len(keys_of([r for r in group if r.order == side], "article"))
                         for side in (0, 1)) for group in groups.values())
    return min(
        side_bound, len(keys_of(rows, "article")) // 2, len(keys_of(rows, "document")) // 2,
        len(keys_of(rows, "witness")) // 4, len(keys_of(rows, "witness_pair")) // 2,
        len(set().union(*(row.representative_keys for row in rows))) // 4,
    )


def allowed_pair(first, second, width_matched):
    return (not (first.keys & second.keys)
            and (not width_matched or first.position_widths == second.position_widths))


def sides(rows):
    return tuple(sorted((r for r in rows if r.order == side), key=lambda r: r.ordering)
                 for side in (0, 1))


def exact_organization_pack(pools, width_matched, upper):
    if upper == 0:
        return []
    groups = []
    for prop, rows in sorted(pools.items()):
        earlier, later = sides(rows)
        anchor_is_earlier = len(earlier) <= len(later)
        anchors, others = (earlier, later) if anchor_is_earlier else (later, earlier)
        for anchor in anchors:
            options = []
            for other in others:
                first, second = (anchor, other) if anchor_is_earlier else (other, anchor)
                if allowed_pair(first, second, width_matched):
                    options.append(((prop, first, second), first.keys | second.keys))
            if options:
                groups.append(options)
    best = []
    active = []

    def visit(index, used):
        nonlocal best
        if len(active) > len(best):
            best = active.copy()
        if len(best) == upper or len(active) + len(groups) - index <= len(best):
            return
        for candidate, keys in groups[index]:
            if not (keys & used):
                active.append(candidate)
                visit(index + 1, used | keys)
                active.pop()
                if len(best) == upper:
                    return
        visit(index + 1, used)

    visit(0, set())
    return best


def pack(pools, families, width_matched):
    bounds = {prop: cardinality_bound(rows, width_matched) for prop, rows in pools.items()}
    org = {p: rows for p, rows in pools.items() if families[p] == "organization_control"}
    org_upper = min(sum(bounds[p] for p in org),
                    cardinality_bound([r for rows in org.values() for r in rows], width_matched))
    packed = exact_organization_pack(org, width_matched, org_upper)
    used = set().union(*(first.keys | second.keys for _, first, second in packed))
    remaining = {p: sides(pools[p]) for p in sorted(pools) if p not in org}
    active = list(remaining)
    while active:
        again = []
        for prop in active:
            earlier, later = remaining[prop]
            pair = next(((first, second) for first in earlier if not first.keys & used
                         for second in later if not second.keys & used
                         and allowed_pair(first, second, width_matched)), None)
            if pair is not None:
                first, second = pair
                packed.append((prop, first, second))
                used.update(first.keys, second.keys)
                again.append(prop)
        active = again
    require(sum(len(first.keys) + len(second.keys) for _, first, second in packed) == len(used)
            and all(first.order == 0 and second.order == 1 for _, first, second in packed),
            "Constructive result failed disjointness or balance")
    return packed, bounds


def row_shapes(rows):
    def histogram(field):
        return dict(sorted(Counter(str(getattr(r, field)) for r in rows).items()))

    return {
        "eligible_rows": len(rows),
        "head_first_head_later": [sum(row.order == side for row in rows) for side in (0, 1)],
        "sentence_index_distance_histogram": histogram("sentence_distance"),
        "both_endpoints_in_zero_one_two_sentences": [sum(row.co_mentions == count for row in rows)
                                                    for count in (0, 1, 2)],
        "first_anchors_in_same_sentence": sum(r.anchor_same_sentence for r in rows),
        "mention_counts_by_physical_order_histogram": histogram("mention_counts_in_order"),
    }


def report_pack(pools, families, width_matched):
    chosen, bounds = pack(pools, families, width_matched)
    result = {}
    for family in sorted(set(families.values())):
        properties = [p for p in pools if families[p] == family]
        family_rows = [r for p in properties for r in pools[p]]
        pairs = [(p, first, second) for p, first, second in chosen if p in properties]
        packed_rows = [r for _, first, second in pairs for r in (first, second)]
        upper = min(sum(bounds[p] for p in properties), cardinality_bound(family_rows, width_matched))
        require(len(pairs) <= upper, "Constructed family result exceeds upper bound")
        result[family] = {
            "constructible_global_pairs": len(pairs),
            "cardinality_upper_bound": upper,
            "exact_org_maximum": len(pairs) if family == "organization_control" else None,
            "at_least_four_disjoint_pairs": len(pairs) >= 4,
            "certified_below_four_pairs": (len(pairs) if family == "organization_control" else upper) < 4,
            "eligible_geometry": row_shapes(family_rows),
            "matched_geometry": row_shapes(packed_rows),
            "properties": {
                prop: {**row_shapes(pools[prop]), "property_cardinality_upper_bound": bounds[prop],
                       "constructed_pairs": sum(p == prop for p, _, _ in pairs)}
                for prop in properties
            },
        }
    return result


def fixture(compact):
    sentences = [["The", "North", "Star", "arrived"], ["Intervening"],
                 ["Red", "River", "followed", "North", "Star"]]
    lead = {0: [(1, 3, "North Star")], 2: [(3, 5, "North Star")]}
    follow = {2: [(0, 2, "Red River")]}
    names = (frozenset({"northstar", "star"}), frozenset({"redriver"}))
    verdict, primary = evidence_geometry(sentences, (0, 2), (lead, follow), names, compact)
    require(verdict == "accepted_evidence_geometry" and primary["order"] == 0
            and primary["position_widths"] == (2, 2) and primary["sentence_distance"] == 2
            and primary["co_mentions"] == 1 and not primary["anchor_same_sentence"],
            "Whole span and original sentence-order fixture changed")
    verdict, switched = evidence_geometry(sentences, (0, 2), (follow, lead), names[::-1], compact)
    require(verdict == "accepted_evidence_geometry" and switched["order"] == 1,
            "Opposite endpoint order fixture changed")
    verdict, _ = evidence_geometry(sentences, (0, 2), ({0: lead[0]}, follow), names, compact)
    require(verdict == "uncovered_exact_endpoint_alias", "Uncovered alias fixture changed")
    verdict, split = evidence_geometry([sentences[0], sentences[1], sentences[2][:3]], (0, 2),
                                       ({0: lead[0]}, follow), names, compact)
    require(verdict == "accepted_evidence_geometry" and split["co_mentions"] == 0,
            "Split endpoint fixture changed")

    def sample(name, order, extra):
        keys = frozenset({("article", name), ("document", name), ("witness_pair", name),
                          ("witness", name + "0"), ("witness", name + "1"), ("name", extra)})
        return EvidenceRow(order, (1, 1), keys, frozenset({name + "a", name + "b"}),
                           name, 1, 0, False, (1, 1))

    # Greedy A-C blocks B through a shared key. Exact search finds A-D and B-E.
    records = [sample("A", 0, "alpha"), sample("B", 0, "shared"), sample("C", 1, "shared"),
               sample("D", 1, "delta"), sample("E", 1, "epsilon")]
    chosen, _ = pack({"X": records}, {"X": "organization_control"}, True)
    require([(first.ordering, second.ordering) for _, first, second in chosen] == [("A", "D"), ("B", "E")],
            "Exact opposite-order packing fixture changed")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--antecedent", required=True, type=Path)
    parser.add_argument("--fewrel-training", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    lock_raw = (HERE / "execution-lock.json").read_bytes()
    lock = json.loads(lock_raw)
    for name, wanted in lock["files"].items():
        read_verified(HERE / name, wanted)
    new_plan = json.loads((HERE / "protocol.json").read_bytes())
    source, previous_plan, prior = load_antecedent(args.antecedent, new_plan)
    fixture(source.compact)
    if args.fixture:
        print("Geometry, alias, order, split, and maximum-packing fixtures passed.")
        return
    require(args.fewrel_training and args.output and not args.output.exists(),
            "Supply the locked FewRel file and a fresh count-output path")

    src = previous_plan["source"]
    private = args.antecedent / "private"
    for name, expected in src["preflight_metadata_sha256"].items():
        read_verified(private / name, expected)
    glossary, glossary_receipt = source.verified_pair(private, src, "rel_info.json", src["direct_relations_bytes"])
    training, training_receipt = source.verified_pair(private, src, "train_annotated.json", src["direct_train_bytes"])
    require(training_receipt == prior["source"] and glossary_receipt == prior["relation_glossary"]
            and len(training) == prior["training_documents"] == 3053
            and training_receipt["same_decompressed_bytes"] and glossary_receipt["same_decompressed_bytes"],
            "The exact training source or glossary changed")
    fewrel_hash = src["fewrel_comparator"]["official_training_sha256"]
    known = source.fewrel_index(read_verified(args.fewrel_training, fewrel_hash))
    specs = previous_plan["families"]
    types = {p: row["endpoint_type"] for row in specs.values() for p in row["relations"]}
    families = {p: family for family, row in specs.items() for p in row["relations"]}
    require(all(isinstance(glossary.get(prop), str) for prop in types), "Locked property label is missing")
    first_pools, _, _ = source.inspect(training, known, types)
    first_matched, _ = source.pack(first_pools)
    require(all(len(first_matched[prop]) == detail["globally_disjoint_constructed_pairs"]
                for family in prior["families"].values()
                for prop, detail in family["properties"].items()),
            "First source pairing failed exact prior count replay")
    first_rows = [r for pairs in first_matched.values() for pair in pairs for r in pair]
    require(len(first_rows) == 104, "First primary witness exclusion pool changed")
    first_keys = frozenset().union(*(r.keys for r in first_rows))
    pools, stats, depth = inspect(source, training, known, types, first_keys)
    restrictions = {
        "two_nominated": lambda r: True,
        "adjacent": lambda r: r.sentence_distance == 1,
        "split": lambda r: r.co_mentions == 0,
        "split_adjacent": lambda r: r.co_mentions == 0 and r.sentence_distance == 1,
        "equal_width": lambda r: r.position_widths[0] == r.position_widths[1],
    }
    summary = {label: report_pack({p: [r for r in rows if keep(r)] for p, rows in pools.items()},
                                  families, label == "equal_width")
               for label, keep in restrictions.items()}
    gate = all(data["at_least_four_disjoint_pairs"] for data in summary["two_nominated"].values())
    total_pairs = sum(data["constructible_global_pairs"] for data in summary["two_nominated"].values())
    result = {
        "study": new_plan["study"], "execution_lock_sha256": digest(lock_raw),
        "protocol_sha256": lock["files"]["protocol.json"],
        "training_documents": len(training), "training_source_receipt": training_receipt,
        "glossary_receipt": glossary_receipt,
        "fewrel_training_sha256": fewrel_hash, "fewrel_training_rows": known[3],
        "first_census_verified_excluded_witnesses": len(first_rows),
        "first_census_verified_excluded_pairs": len(first_rows) // 2,
        "per_property_source_boundary": {
            p: {"family": families[p], "official_property_label": glossary[p], "endpoint_type": types[p],
                "criteria_counts": dict(stats[p]), "publisher_evidence_count_histogram": dict(depth[p])}
            for p in types
        },
        "position_only_null": {"rows": 2 * total_pairs, "constant_side_correct": total_pairs,
                               "balanced_pairs": total_pairs, "constant_side_both_correct_pairs": 0},
        "endpoint_type_only_null_probability": 0.5,
        "packing": summary,
        "structural_capacity_gate": gate,
        "semantic_review_performed": False,
        "model_scoring_performed": False,
        "source_downloads": 0,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"primary_structural_capacity_gate": gate,
                      "globally_disjoint_pairs": {
                          view: {family: row["constructible_global_pairs"] for family, row in groups.items()}
                          for view, groups in summary.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
