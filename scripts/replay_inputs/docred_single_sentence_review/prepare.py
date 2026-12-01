#!/usr/bin/env python3
"""Prepare sealed DocRED role-review packets without interpreting sources."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from hmac import digest as hmac_digest
import importlib.util
import json
import os
from pathlib import Path
from secrets import token_bytes
import sys
from urllib.parse import quote


BASE = Path(__file__).resolve().parent


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def read(path, expected=None):
    blob = path.read_bytes()
    require(expected is None or digest(blob) == expected, "registered source changed")
    return json.loads(blob) if path.suffix == ".json" else blob


def write(path, payload):
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return digest(text.encode())


def load_census(root, plan):
    for name, expected in plan["antecedent"].items():
        read(root / name, expected)
    spec = importlib.util.spec_from_file_location("verified_docred_census", root / "census.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def choose_rows(census, selected, family_map, quotas):
    groups = {}
    for family, quota in quotas.items():
        keys = sorted(p for p, fam in family_map.items() if fam == family)
        prepared = {p: sorted(selected[p], key=lambda pair: digest(census.canonical(
            ["docred-role-review-subset-v1", p, [r.ordering for r in pair]]))) for p in keys}
        result = []
        for index in range(max(map(len, prepared.values()))):
            for p in keys:
                if index < len(prepared[p]) and len(result) < quota:
                    result.append((p, prepared[p][index]))
        require(len(result) == quota, "registered review quota unavailable")
        groups[family] = result
    rows = [r for pairs in groups.values() for _, pair in pairs for r in pair]
    require(all(a.order == 0 and b.order == 1 for pairs in groups.values() for _, (a, b) in pairs)
            and sum(len(r.keys) for r in rows) == len(set().union(*(r.keys for r in rows))),
            "review rows failed fixed balance or independence")
    return groups


def locate(census, training, wanted):
    by_id = {}
    for offset, doc in enumerate(training):
        for relation in doc["labels"]:
            h, t, p = (relation[k] for k in ("h", "t", "r"))
            if p not in wanted:
                continue
            evidence = sorted(set(relation.get("evidence", [])))
            if len(evidence) != 1:
                continue
            ix, = evidence
            tokens = doc["sents"][ix]
            fingerprint = census.sentence_key(tokens)
            key = digest(census.canonical(["docred-source-census-v1", p, offset, h, t, ix, fingerprint]))
            if key not in wanted[p]:
                continue
            require(key not in by_id, "duplicate raw witness resolution")
            head, tail = (doc["vertexSet"][vertex] for vertex in (h, t))
            hl, = [m for m in head if m["sent_id"] == ix]
            tl, = [m for m in tail if m["sent_id"] == ix]
            by_id[key] = {
                "article_title": doc["title"], "training_document_offset": offset,
                "article_attribution_url": "https://en.wikipedia.org/wiki/" + quote(doc["title"].replace(" ", "_"), safe=""),
                "positive_publisher_label": relation, "original_sentence_tokens": tokens,
                "head_entity_mentions": head, "tail_entity_mentions": tail,
                "head_span": hl["pos"], "tail_span": tl["pos"], "witness_sha256": fingerprint,
            }
    require(set(by_id) == set().union(*wanted.values()), "raw source witness resolution incomplete")
    return by_id


def score(seed, *parts):
    return hmac_digest(seed, json.dumps(parts, separators=(",", ":")).encode(), "sha256")


def masked(tokens, head, tail, head_marker, tail_marker):
    edits = sorted(((*head, head_marker), (*tail, tail_marker)))
    (a, b, ma), (c, d, mb) = edits
    require(0 <= a < b <= c < d <= len(tokens) and not ({ma, mb} & set(tokens)),
            "ambiguous local marker placement")
    result = " ".join([*tokens[:a], ma, *tokens[b:c], mb, *tokens[d:]])
    require(result.count(ma) == result.count(mb) == 1, "rendered role marker is not unique")
    return result


def packet(view, seed, witnesses, metadata, glossary, plan):
    order = sorted(witnesses, key=lambda key: score(seed, "request-order", view, key))
    rows, blind_gold = [], {}
    for key in order:
        raw = witnesses[key]
        family, pid, pair = metadata[key]
        mk = ["[J]", "[K]"]
        flip = score(seed, "marker-order", view, key)[0] & 1
        h, t = mk[flip], mk[1 - flip]
        text = masked(raw["original_sentence_tokens"], raw["head_span"], raw["tail_span"], h, t)
        recipe = plan["role_templates"][pid]
        options = [recipe.format(h=h, t=t), recipe.format(h=t, t=h)]
        orientation = score(seed, "option-order", view, key)[0] & 1
        ID = score(seed, "public-id", view, key).hex()[:24]
        require(ID not in blind_gold and options[0] != options[1], "review item IDs or options are ambiguous")
        rows.append({
            "id": ID, "local_evidence": text, "relation": glossary[pid],
            "A": options[orientation], "B": options[1 - orientation],
        })
        blind_gold[ID] = {"annotated_option": "AB"[orientation], "witness_key": key,
                          "family": family, "publisher_property_id": pid, "paired_source_key": pair}
    require({r["id"] for r in rows} == set(blind_gold), "review packet has unscored items")
    return rows, blind_gold


def fixture():
    row = masked(["Amber", "was", "the", "parent", "of", "Cedar"], [5, 6], [0, 1], "[K]", "[J]")
    require(row == "[J] was the parent of [K]", "role span fixture changed")
    seed = bytes(32)
    require(len({score(seed, tag, side, "1") for tag in ("request-order", "marker-order", "option-order", "public-id")
                 for side in ("A", "B")}) == 8, "review randomization namespaces collided")


def verify_permissions(paths):
    require(all(p.stat().st_mode & 0o777 == 0o600 for p in paths), "review file permission is broader than 0600")


def run(root, fewrel, out, plan, lock):
    census = load_census(root, plan)
    prior = read(root / "aggregate.json")
    src_plan = read(root / "protocol.json")
    params = src_plan["source"]
    direct = root / "private"
    for name, expected in params["preflight_metadata_sha256"].items():
        read(direct / name, expected)
    glossary, lex = census.verified_pair(direct, params, "rel_info.json", params["direct_relations_bytes"])
    training, observed = census.verified_pair(direct, params, "train_annotated.json", params["direct_train_bytes"])
    require(lex == prior["relation_glossary"] and observed == prior["source"], "source changed since original census")
    known = census.fewrel_index(census.read(fewrel, params["fewrel_comparator"]["official_training_sha256"]))
    properties = {p: row["endpoint_type"] for row in src_plan["families"].values() for p in row["relations"]}
    family_map = {p: f for f, row in src_plan["families"].items() for p in row["relations"]}
    primary, _, _ = census.inspect(training, known, properties)
    selected, _ = census.pack(primary)
    require(all(len(selected[p]) == row["globally_disjoint_constructed_pairs"]
                for group in prior["families"].values() for p, row in group["properties"].items()),
            "original independent witness selection changed")
    groups = choose_rows(census, selected, family_map, plan["selected_pairs"])
    metadata = {row.ordering: (family, pid, digest(census.canonical([a.ordering, b.ordering])))
                for family, pairs in groups.items() for pid, (a, b) in pairs for row in (a, b)}
    wanted = {p: {key for key, (_, pid, _) in metadata.items() if pid == p} for p in properties}
    wanted = {p: keys for p, keys in wanted.items() if keys}
    sources = locate(census, training, wanted)
    require(len(sources) == 2 * sum(plan["selected_pairs"].values()), "roster count changed")
    out.mkdir(mode=0o700)
    custody, reviews = out / "custody", out / "reviewers"
    for path in (custody, reviews):
        path.mkdir(mode=0o700)
    seed = token_bytes(32)
    with (custody / "order-seed.bin").open("xb") as stream:
        stream.write(seed)
    packet_map = {}
    payloads = {}
    for side in ("A", "B"):
        rows, target = packet(side, seed, sources, metadata, glossary, plan)
        payloads[side] = rows
        packet_map[side] = target
    identifiers = [{r["id"] for r in payloads[side]} for side in ("A", "B")]
    require(identifiers[0].isdisjoint(identifiers[1])
            and all(set(row) == {"id", "local_evidence", "relation", "A", "B"} for rows in payloads.values() for row in rows),
            "blind labels or identities appear in a reviewer packet")
    order_keys = [[packet_map[side][r["id"]]["witness_key"] for r in payloads[side]] for side in ("A", "B")]
    require(set(order_keys[0]) == set(order_keys[1]) and order_keys[0] != order_keys[1],
            "review packets do not share cases with distinct order")
    vote_guidance = (BASE / "REVIEWER_RUBRIC.md").read_text()
    outputs = {}
    for side, rows in payloads.items():
        path = reviews / f"packet-{side}.json"
        outputs[path.name] = write(path, {"instructions": vote_guidance, "items": rows})
        blank = reviews / f"votes-{side}-blank.json"
        outputs[blank.name] = write(blank, [{"id": r["id"], "direction": None, "directness": None} for r in rows])
    nested = write(custody / "source-witnesses.json", sources)
    truth = write(custody / "truth-join.json", packet_map)
    verify_permissions(list(custody.iterdir()) + list(reviews.iterdir()))
    order_diff = sum(a != b for a, b in zip(*order_keys, strict=True))
    result = {
        "source_scope": "original DocRED publisher train only",
        "execution_lock_sha256": lock, "source_train_sha256": observed["author_sha256"],
        "source_roster_count": len(sources), "pairs_by_family": {k: len(v) for k, v in groups.items()},
        "strict_all_pairs_disjoint_under_original_fingerprints": True,
        "packet_count": len(payloads), "items_in_each_packet": len(sources), "order_positions_different": order_diff,
        "independent_randomization_scopes": True, "masked_endpoint_only": True,
        "external_contact_or_model_scores": 0, "review_votes_opened_or_created": 0,
        "public_release_of_packet_data": False, "blind_packet_pins": outputs,
        "role_truth_seal_sha256": truth, "source_witness_seal_sha256": nested, "private_seed_sha256": digest(seed),
    }
    write(out / "readiness.json", result)
    print(json.dumps({key: result[key] for key in ("pairs_by_family", "packet_count", "items_in_each_packet",
                                                    "order_positions_different", "review_votes_opened_or_created")},
                     sort_keys=True))


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--fewrel-training", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--fixture", action="store_true")
    args = cli.parse_args()
    lock_path = BASE / "execution-lock.json"
    lock = read(lock_path)
    for name, expected in lock["files"].items():
        read(BASE / name, expected)
    fixture()
    if args.fixture:
        print("Generated anonymized endpoint placement and independent packet namespaces passed.")
        return
    require(args.source and args.fewrel_training and args.output and not args.output.exists(),
            "supply immutable training source paths and fresh packet storage")
    run(args.source, args.fewrel_training, args.output, read(BASE / "protocol.json"), digest(lock_path.read_bytes()))


if __name__ == "__main__":
    main()
