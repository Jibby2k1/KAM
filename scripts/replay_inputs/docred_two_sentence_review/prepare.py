#!/usr/bin/env python3
"""Build sealed, independent DocRED reviewer packets from a frozen split census."""

import argparse
from collections import defaultdict
from hashlib import sha256
from hmac import digest as hmac
import importlib.util
import json
import os
from pathlib import Path
from secrets import token_bytes
import sys
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
MARKERS = ("[J]", "[K]")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"Locked input changed: {path.name}")
    return raw


def write(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    require(path.stat().st_mode & 0o777 == 0o600, "Private file permissions changed")
    return sha(raw)


def scope_hash(seed, *parts):
    return hmac(seed, json.dumps(parts, separators=(",", ":")).encode(), "sha256")


def load_audit(path, plan):
    locked = {name: read(path / name, check) for name, check in plan["source_audit_lock"].items()}
    lock = json.loads(locked["execution-lock.json"])
    for name, expected in lock["files"].items():
        read(path / name, expected)
    spec = importlib.util.spec_from_file_location("verified_two_sentence_census", path / "census.py")
    audit = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit
    sys.dont_write_bytecode = True
    spec.loader.exec_module(audit)
    return audit, json.loads(locked["protocol.json"]), json.loads(locked["aggregate.json"])


def reproduce(args, plan):
    audit, audit_plan, report = load_audit(args.audit, plan)
    require(report["structural_capacity_gate"] is False, "The original three-family decision changed")
    source, old_plan, old_counts = audit.load_antecedent(args.antecedent, audit_plan)
    details = old_plan["source"]
    private = args.antecedent / "private"
    for name, expected in details["preflight_metadata_sha256"].items():
        read(private / name, expected)
    training, training_receipt = source.verified_pair(private, details, "train_annotated.json",
                                                      details["direct_train_bytes"])
    glossary, glossary_receipt = source.verified_pair(private, details, "rel_info.json",
                                                      details["direct_relations_bytes"])
    require(training_receipt == report["training_source_receipt"] == old_counts["source"]
            and glossary_receipt == report["glossary_receipt"] == old_counts["relation_glossary"]
            and len(training) == report["training_documents"] == 3053,
            "The exact training cache changed")
    known = source.fewrel_index(read(args.fewrel_training, report["fewrel_training_sha256"]))
    require(known[3] == report["fewrel_training_rows"] == 44800, "The exact training overlap screen changed")
    types = {p: row["endpoint_type"] for row in old_plan["families"].values() for p in row["relations"]}
    families = {p: f for f, row in old_plan["families"].items() for p in row["relations"]}
    first_pool, _, _ = source.inspect(training, known, types)
    first_pairs, _ = source.pack(first_pool)
    require(all(len(first_pairs[p]) == entry["globally_disjoint_constructed_pairs"]
                for row in old_counts["families"].values() for p, entry in row["properties"].items()),
            "The first census exclusion set failed replay")
    first_keys = frozenset().union(*(r.keys for pairs in first_pairs.values() for pair in pairs for r in pair))
    pool, _, _ = audit.inspect(source, training, known, types, first_keys)
    pool = {p: [r for r in rows if r.co_mentions == 0] for p, rows in pool.items()}
    split_pairs, _ = audit.pack(pool, families, width_matched=False)
    for family, data in report["packing"]["split"].items():
        active = {p: 0 for p, f in families.items() if f == family}
        for p, _, _ in split_pairs:
            if p in active:
                active[p] += 1
        require(sum(active.values()) == data["constructible_global_pairs"]
                and active == {p: detail["constructed_pairs"] for p, detail in data["properties"].items()},
                "The frozen split witness packing failed replay")
    require(plan["chosen_boundary"]["name"] == "split"
            and all(report["packing"]["split"][f]["constructible_global_pairs"] == expected
                    for f, expected in plan["chosen_boundary"]["verified_available_pairs"].items()),
            "The locked evidence boundary failed replay")
    return audit, audit_plan, source, training, glossary, families, split_pairs


def choose(source, split_pairs, families, plan):
    buckets = defaultdict(list)
    for prop, first, second in split_pairs:
        buckets[prop].append((first, second))
    chosen = {}
    for family, quota in plan["chosen_boundary"]["selected_pairs"].items():
        groups = {p: sorted(buckets[p], key=lambda pair: sha(source.canonical(
            [plan["study"], p, pair[0].ordering, pair[1].ordering])))
            for p in sorted(families) if families[p] == family}
        pairs = []
        for index in range(max(map(len, groups.values()))):
            for p, ordered in groups.items():
                if index < len(ordered) and len(pairs) < quota:
                    pairs.append((p, *ordered[index]))
        require(len(pairs) == quota, "Locked family quota is unavailable")
        chosen[family] = pairs
    rows = [r for pairs in chosen.values() for _, a, b in pairs for r in (a, b)]
    require(sum(len(r.keys) for r in rows) == len(frozenset().union(*(r.keys for r in rows))),
            "The fixed blind cases share exact source fingerprints")
    require(all(a.order == 0 and b.order == 1 and a.co_mentions == b.co_mentions == 0
                for pairs in chosen.values() for _, a, b in pairs),
            "The fixed blind cases escaped the split or position boundary")
    return chosen


def locate(audit, audit_plan, source, training, chosen):
    metadata = {}
    for family, pairs in chosen.items():
        for prop, first, second in pairs:
            pair_key = sha(source.canonical([first.ordering, second.ordering]))
            for row in (first, second):
                metadata[row.ordering] = (family, prop, pair_key, row.order)
    relevant = {entry[1] for entry in metadata.values()}
    found = {}
    for offset, article in enumerate(training):
        sents = article["sents"]
        for edge in article["labels"]:
            prop, ha, ta = (edge[k] for k in ("r", "h", "t"))
            if prop not in relevant:
                continue
            indices = tuple(sorted(set(edge.get("evidence", []))))
            if len(indices) != 2:
                continue
            witness = tuple(source.sentence_key(sents[i]) for i in indices)
            key = sha(source.canonical([audit_plan["study"], prop, offset, ha, ta, indices, witness]))
            if key not in metadata:
                continue
            family, _, pair_key, order = metadata[key]
            require(key not in found, "The locked source witness resolved ambiguously")
            head, tail = (article["vertexSet"][idx] for idx in (ha, ta))
            (hs, hn), (ts, tn) = (source.spans_and_aliases(head, sents), source.spans_and_aliases(tail, sents))
            category, geometry = audit.evidence_geometry(sents, indices, (hs, ts), (hn, tn), source.compact)
            require(category == "accepted_evidence_geometry" and not geometry["co_mentions"]
                    and geometry["order"] == order, "A resolved original witness changed geometry")
            title = article["title"]
            found[key] = {
                "family": family,
                "pair_key": pair_key,
                "article_title": title,
                "article_attribution_url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe=""),
                "training_document_offset": offset,
                "publisher_label": edge,
                "sentence_indices": indices,
                "witness_fingerprints": witness,
                "evidence_sentences": [sents[i] for i in indices],
                "head_whole_spans": [sorted({(a, b) for a, b, _ in hs.get(i, ())}) for i in indices],
                "tail_whole_spans": [sorted({(a, b) for a, b, _ in ts.get(i, ())}) for i in indices],
            }
    require(set(found) == set(metadata), "The fixed blind witnesses did not fully resolve")
    return found


def masked(tokens, head, tail, head_marker, tail_marker):
    require(bool(head) != bool(tail) and not any(marker in " ".join(tokens) for marker in MARKERS),
            "A blind sentence has ambiguous endpoint marker assignment")
    edits = sorted([(a, b, head_marker) for a, b in head] + [(a, b, tail_marker) for a, b in tail])
    masked_tokens = []
    end = 0
    for start, stop, marker in edits:
        require(end <= start < stop <= len(tokens), "A blind replacement did not use a complete unambiguous span")
        masked_tokens.extend(tokens[end:start])
        masked_tokens.append(marker)
        end = stop
    masked_tokens.extend(tokens[end:])
    result = " ".join(masked_tokens)
    require(result.count(head_marker) == len(head) and result.count(tail_marker) == len(tail),
            "Blind mask count or span preservation changed")
    return result


def packet(side, seed, records, glossary, plan):
    ranked = sorted(records, key=lambda key: scope_hash(seed, "request_order", side, key))
    rows, truth = [], {}
    for key in ranked:
        record = records[key]
        prop = record["publisher_label"]["r"]
        marker_flip = scope_hash(seed, "marker_assignment", side, key)[0] & 1
        head, tail = MARKERS[marker_flip], MARKERS[1 - marker_flip]
        shown = [masked(sentence, hs, ts, head, tail)
                 for sentence, hs, ts in zip(record["evidence_sentences"], record["head_whole_spans"],
                                            record["tail_whole_spans"])]
        glossary_line = plan["role_templates"][prop]
        options = [glossary_line.format(h=head, t=tail), glossary_line.format(h=tail, t=head)]
        ab_flip = scope_hash(seed, "option_orientation", side, key)[0] & 1
        item_id = scope_hash(seed, "reviewer_item_id", side, key).hex()[:24]
        require(item_id not in truth and options[0] != options[1], "Opaque case or direction mapping collided")
        require(((head in shown[0]) != (head in shown[1])) and ((tail in shown[0]) != (tail in shown[1])),
                "Blind display escaped the split-endpoint boundary")
        rows.append({"id": item_id, "evidence_sentences": shown, "relation": glossary[prop],
                     "A": options[ab_flip], "B": options[1 - ab_flip]})
        truth[item_id] = {"source_witness_key": key, "pair_key": record["pair_key"], "family": record["family"],
                          "property": prop, "annotated_option": "AB"[ab_flip],
                          "head_marker": head, "tail_marker": tail}
    return rows, truth


def fixture():
    line = ["A", "Blue", "River", "joins", "Blue", "River", "."]
    require(masked(line, [(1, 3), (4, 6)], [], "[K]", "[J]") == "A [K] joins [K] .",
            "Repeated whole endpoint replacement fixture changed")
    schemes = {scope_hash(bytes(32), label, reviewer, "abstract") for label in
               ("request_order", "marker_assignment", "option_orientation", "reviewer_item_id")
               for reviewer in ("A", "B")}
    require(len(schemes) == 8, "Blind assignment scope fixture changed")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--antecedent", type=Path, required=True)
    parser.add_argument("--fewrel-training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execution_lock = (HERE / "execution-lock.json").read_bytes()
    frozen = {name: read(HERE / name, expected)
              for name, expected in json.loads(execution_lock)["files"].items()}
    plan = json.loads(frozen["protocol.json"])
    rubric = frozen["REVIEWER_RUBRIC.md"].decode()
    fixture()
    require(not args.output.exists(), "Supply a fresh private output path")
    audit, audit_plan, source, training, glossary, families, pairs = reproduce(args, plan)
    chosen = choose(source, pairs, families, plan)
    records = locate(audit, audit_plan, source, training, chosen)
    expected = 2 * sum(plan["chosen_boundary"]["selected_pairs"].values())
    require(len(records) == expected == 32, "Locked two-family case count changed")

    seed = token_bytes(32)
    prepared = {s: packet(s, seed, records, glossary, plan) for s in ("A", "B")}
    order_a, order_b = [[truth[row["id"]]["source_witness_key"] for row in rows]
                        for rows, truth in prepared.values()]
    sets = [{r["id"] for r in rows} for rows, _ in prepared.values()]
    require(set(order_a) == set(order_b) == set(records) and order_a != order_b
            and all(len(ids) == expected for ids in sets) and sets[0].isdisjoint(sets[1]),
            "Masked packet case identity or independent ordering changed")
    require(all(set(row) == {"id", "evidence_sentences", "relation", "A", "B"}
                for rows, _ in prepared.values() for row in rows), "Blind packet has hidden metadata")

    args.output.mkdir(mode=0o700)
    reviewers = args.output / "reviewers"
    custody = args.output / "custody"
    for path in (reviewers, custody):
        path.mkdir(mode=0o700)
    seed_path = custody / "review-seed.bin"
    with seed_path.open("xb") as stream:
        stream.write(seed)
    private_hashes = {
        "review-seed.bin": sha(seed),
        "source-witnesses.json": write(custody / "source-witnesses.json", records),
        "truth-join.json": write(custody / "truth-join.json", {s: truth for s, (_, truth) in prepared.items()}),
    }
    reviewer_hashes = {}
    for side, (rows, _) in prepared.items():
        packet_name = f"packet-{side}.json"
        blank_name = f"votes-{side}-blank.json"
        reviewer_hashes[packet_name] = write(reviewers / packet_name, {"instructions": rubric, "items": rows})
        reviewer_hashes[blank_name] = write(reviewers / blank_name, [
            {"id": r["id"], "direction": None, "directness": None} for r in rows])
    require(all(p.stat().st_mode & 0o777 == 0o700 for p in (args.output, reviewers, custody))
            and seed_path.stat().st_mode & 0o777 == 0o600, "Private directory or seed permissions changed")
    receipt = {
        "study": plan["study"], "execution_lock_sha256": sha(execution_lock),
        "protocol_sha256": sha(frozen["protocol.json"]), "source_audit_structural_gate": False,
        "selected_boundary": plan["chosen_boundary"]["name"],
        "available_pairs": plan["chosen_boundary"]["verified_available_pairs"],
        "selected_pairs": plan["chosen_boundary"]["selected_pairs"],
        "fixed_source_witnesses": len(records), "independent_reviewer_packets": len(prepared),
        "items_each": expected, "reviewer_files_sha256": reviewer_hashes, "custody_files_sha256": private_hashes,
        "verdicts_collected": 0, "model_scores_generated": 0, "source_downloads": 0,
    }
    print(json.dumps({"readiness_sha256": write(args.output / "readiness.json", receipt),
                      "items_each": expected, "fixed_source_witnesses": len(records),
                      "selected_pairs": receipt["selected_pairs"]}, sort_keys=True))


if __name__ == "__main__":
    main()
