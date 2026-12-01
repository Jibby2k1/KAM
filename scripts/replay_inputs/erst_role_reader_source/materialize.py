"""Build a private reader/label packet from the already sealed eRST source audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

PROTOCOL = "bc9aa684591dcf78d7ae45a04d9c943b4681104d92e82424a0508b60fc2d9942"
AUDIT = "608c8b59736ac3270d34d81e409702773e2d7638c10e4eaa81be5a5ccc25233b"
FETCH = "af33d5b2212bab9880de97a89198b03ab83c26f20b6455e9917143aebba1e66a"


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(obj):
    return hashlib.sha256(pack(obj)).hexdigest()


def read_with_sha(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("file changed outside the exact preregistered commitment")
    return raw


def configuration():
    return json.loads(read_with_sha(Path(__file__).with_name("protocol.json"), PROTOCOL))


def imported_source(source_dir):
    read_with_sha(source_dir / "audit.py", AUDIT)
    read_with_sha(source_dir / "fetch_pinned_train.py", FETCH)
    sys.path.insert(0, str(source_dir))
    import audit
    import fetch_pinned_train
    if Path(audit.__file__).parent != source_dir or Path(fetch_pinned_train.__file__).parent != source_dir:
        raise ValueError("unexpected module paths for locked source replay")
    return audit, fetch_pinned_train


def locked_rows(source_dir, config):
    audit, source = imported_source(source_dir)
    pins = config["source_audit"]
    aggregate = json.loads(read_with_sha(source_dir / "aggregate.json", pins["aggregate_sha256"]))
    if aggregate["protocol_sha256"] != pins["protocol_sha256"]:
        raise ValueError("source protocol changed during archive replay")
    rules = source.specification()
    private = source_dir / "private"
    manifest, identity = source.read_roster(rules["source"], private / "roster.json")
    if identity != aggregate["private_roster_sha256"]:
        raise ValueError("training roster hash no longer matches the archived source witness")
    rows, documents = [], {}
    for item in manifest["entries"]:
        file_name = Path(item["path"]).name
        raw = (private / "rs4" / file_name).read_bytes()
        if len(raw) != item["bytes"] or source.git_blob(raw) != item["git_blob"]:
            raise ValueError("native source release digest mismatch")
        candidates, article, _, _ = audit.extract(raw, item["genre"], rules["semantic_relations"])
        if article in documents:
            raise ValueError("historical unique source witness is unavailable")
        documents[article] = (file_name, raw)
        rows.extend(candidates)

    capture = []
    readback_validator = audit.check_witness

    def save_and_validate(chosen, *args):
        capture.extend(chosen)
        return readback_validator(chosen, *args)

    with patch.object(audit, "check_witness", save_and_validate):
        replay = audit.solve(rows, rules["semantic_relations"], True, rules["gates"]["per_family_pairs"])
    if (replay != aggregate["joint_same_genre_gate"] or replay["witness_sha256"] != pins["matching_witness_sha256"]
            or len(capture) != pins["expected_sources"]):
        raise ArithmeticError("exact same-genre archived assembly could not be reproduced")
    return audit, rules, documents, capture


def native_words(raw_segment):
    if len(raw_segment):
        raise ValueError("mixed native segment XML does not have unambiguous release words")
    text = (raw_segment.text or "").strip()
    tokens = text.split(" ")
    if any(not word or "[MASK]" in word or any(ch.isspace() for ch in word) for word in tokens):
        raise ValueError("native segment spacing does not have unambiguous release word positions")
    return text, tokens


def lexical(value):
    import unicodedata
    return " ".join(re.sub(r"[^\w]+|_+", " ", unicodedata.normalize("NFKC", value).casefold()).split())


def mask_source_signals(flattened, spans, raw_signals):
    if not raw_signals:
        return None, [], "no_attached_publisher_dm"
    coords = set()
    types = set()
    for signal in raw_signals:
        token_string = signal.get("tokens", "")
        status = signal.get("status", "")
        if status not in ("", "gold"):
            return None, [], "publisher_status_not_gold"
        types.add("explicit_gold" if status == "gold" else "legacy_unstated")
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", token_string):
            return None, [], "malformed_publisher_coordinates"
        positions = [int(x) for x in token_string.split(",")]
        if positions != sorted(set(positions)) or positions[-1] > len(flattened):
            return None, [], "nonunique_or_out_of_document_coordinates"
        if not all(any(a <= pos <= b for a, b in spans) for pos in positions):
            return None, [], "at_least_one_marker_token_outside_admitted_edus"
        named = lexical(signal.get("subtype", ""))
        seen = lexical(" ".join(flattened[pos - 1] for pos in positions))
        if not named or named != seen:
            return None, [], "publisher_subtype_coordinate_readback_disagreement"
        coords.update(positions)
    masked = []
    for begin, end in spans:
        masked.append(" ".join("[MASK]" if pos in coords else flattened[pos - 1]
                               for pos in range(begin, end + 1)))
    reason = "verified_" + "_and_".join(sorted(types))
    return masked, sorted(coords), reason


def episode(audit, rules, item, source_name, raw):
    xml = ET.fromstring(raw)
    nodes = {int(x.attrib["id"]): x for x in xml.find("./body") if x.tag in {"segment", "group"}}
    children = defaultdict(list)
    for ident, node in nodes.items():
        if node.get("parent") is not None:
            children[int(node.attrib["parent"])].append(ident)
    definitions = {node.attrib["name"]: node.attrib["type"] for node in xml.findall("./header/relations/rel")}
    mapping = rules["semantic_relations"][item.relation]
    geometry = []
    for sat, obj in nodes.items():
        edge = obj.get("relname")
        if obj.tag != "segment" or edge not in mapping or obj.get("parent") is None:
            continue
        nuc = audit.nucleus(int(obj.attrib["parent"]), nodes, children, definitions)
        if nuc is not None and audit.sha(("kam-erst-discourse-role-source-v1", item.article, sat, nuc, edge)) == item.geometry:
            geometry.append((sat, nuc, edge))
    if len(geometry) != 1:
        raise ArithmeticError("source witness cannot be joined to exactly one native primary edge")
    sat, nuc, edge = geometry[0]
    semantic = (sat, nuc) if mapping[edge] == "satellite" else (nuc, sat)
    if (semantic[0] < semantic[1]) != item.role_first:
        raise ArithmeticError("semantic order differs from the preregistered source witness")
    flattened, texts, coordinates = [], {}, {}
    for ident in sorted(nodes):
        if nodes[ident].tag != "segment":
            continue
        text, tokens = native_words(nodes[ident])
        texts[ident] = text
        low = len(flattened) + 1
        flattened.extend(tokens)
        coordinates[ident] = (low, len(flattened))
    spans = [coordinates[i] for i in semantic]
    literal = [texts[i] for i in semantic]
    if any(flattened[low - 1:high] != text.split(" ") for (low, high), text in zip(spans, literal, strict=True)):
        raise ArithmeticError("native token coordinate readback failed")
    attached = [s.attrib for s in xml.findall(".//signal") if s.get("source") == str(sat) and s.get("type") == "dm"]
    masked, positions, disposition = mask_source_signals(flattened, spans, attached)
    if masked is not None:
        for before, after, (begin, end) in zip(literal, masked, spans, strict=True):
            a, b = before.split(" "), after.split(" ")
            if len(a) != len(b) or len(a) != end - begin + 1:
                raise ArithmeticError("marker edit did not preserve exact source token count")
            updated = {begin + i for i, (lhs, rhs) in enumerate(zip(a, b, strict=True)) if lhs != rhs}
            if updated != set(positions) & set(range(begin, end + 1)):
                raise ArithmeticError("marker edit changed words outside publisher coordinates")
    return {"choices": literal, "masked_choices": masked, "marker_disposition": disposition,
            "native_edu_ids": list(semantic), "native_edu_token_intervals": spans,
            "native_marker_document_tokens": positions, "source_object": source_name,
            "native_edge_label": edge, "native_role_first": item.role_first,
            "genre": item.genre, "relation": item.relation, "item_key": item.geometry}


def tiles(item, pair_key, questions):
    readers, masked, labels = [], [], []
    orientation_key = int(sha(("first_display_layout", item["item_key"]))[-1], 16) % 2
    options = [(orientation_key, 1 - orientation_key), (1 - orientation_key, orientation_key)]
    for role, question in enumerate(questions):
        for layout in options:
            row_id = sha(("erst-presentation-v1", item["item_key"], role, layout))
            readers.append({"id": row_id, "question": question,
                            "choices": [item["choices"][choice] for choice in layout]})
            if item["masked_choices"] is not None:
                masked.append({"id": row_id, "question": question,
                               "choices": [item["masked_choices"][choice] for choice in layout]})
            sidecar = dict((k, v) for k, v in item.items() if k not in ("choices", "masked_choices"))
            sidecar.update({"id": row_id, "pair_key": pair_key, "target_slot": layout.index(role),
                            "asked_role_index": role, "display_layout": layout})
            labels.append(sidecar)
    return readers, masked, labels


def check_tile(rows, labels, masked):
    masks = {r["id"] for r in masked}
    if len(rows) != 4 or len(labels) != 4 or len(masks) not in (0, 4):
        raise ValueError("source does not tile each complementary query across both layouts")
    if any(set(reader) != {"id", "question", "choices"} for reader in rows + masked):
        raise ValueError("private labels or source positions appeared in the reader packet")
    groups = {r["id"]: r for r in rows}
    by_layout = defaultdict(list)
    by_query = defaultdict(list)
    for label in labels:
        reader = groups[label["id"]]
        by_layout[label["display_layout"]].append((label["target_slot"], reader["choices"]))
        by_query[label["asked_role_index"]].append((label["target_slot"], reader["choices"]))
    if len(by_layout) != 2 or len(by_query) != 2:
        raise ArithmeticError("missing complement or layout reversal")
    for items in by_layout.values():
        if {slot for slot, _ in items} != {0, 1} or items[0][1] != items[1][1]:
            raise ArithmeticError("complement changed the candidates or kept the same target")
    for items in by_query.values():
        if {slot for slot, _ in items} != {0, 1} or items[0][1] != list(reversed(items[1][1])):
            raise ArithmeticError("layout mirror failed its sequence and answer parity")
    if masks and masks != set(groups):
        raise ArithmeticError("marker-mask row identity differs from exact visible tile")


def fixture():
    fake = ["As", "a", "result", "it", "changed", "water", "froze", "elsewhere"]
    spans = [(1, 5), (6, 7)]
    marker = {"status": "gold", "tokens": "1,2,3", "subtype": "as a result"}
    words, positions, note = mask_source_signals(fake, spans, [marker])
    assert words == ["[MASK] [MASK] [MASK] it changed", "water froze"] and positions == [1, 2, 3]
    assert note == "verified_explicit_gold"
    assert mask_source_signals(fake, spans, [dict(marker, tokens="8")])[2] == "at_least_one_marker_token_outside_admitted_edus"
    assert mask_source_signals(fake, spans, [dict(marker, tokens="2,3")])[2] == "publisher_subtype_coordinate_readback_disagreement"
    assert mask_source_signals(fake, spans, [dict(marker, tokens="1,1")])[2] == "nonunique_or_out_of_document_coordinates"
    assert mask_source_signals(fake, spans, [dict(marker, status="auto")])[2] == "publisher_status_not_gold"
    synthetic = {"choices": ["As a result it changed", "water froze"], "masked_choices": words,
                 "item_key": "generated-fixture", "relation": "cause"}
    readers, masks, labels = tiles(synthetic, "a", configuration()["questions_in_semantic_order"]["cause"])
    check_tile(readers, labels, masks)


def write_rows(out, name, rows):
    data = b"".join(pack(row) + b"\n" for row in sorted(rows, key=lambda r: r["id"]))
    dest = out / name
    with dest.open("xb") as stream:
        stream.write(data)
    dest.chmod(0o600)
    return hashlib.sha256(data).hexdigest()


def run(source_dir, out):
    config = configuration()
    audit, rules, body, selected = locked_rows(source_dir, config)
    cells = defaultdict(list)
    for item in selected:
        cells[(item.relation, item.genre, item.role_first)].append(item)
    readers, masks, labels = [], [], []
    marker_counts = Counter()
    complete_marked_pairs = Counter()
    marker_counts_by_relation = defaultdict(Counter)
    counts_by_role_and_native_order = defaultdict(Counter)
    pair_count = 0
    for relation, genre in sorted({(r.relation, r.genre) for r in selected}):
        before = sorted(cells[relation, genre, True], key=lambda row: row.geometry)
        after = sorted(cells[relation, genre, False], key=lambda row: row.geometry)
        for left, right in zip(before, after, strict=True):
            pair_count += 1
            pair_key = sha(("erst-match-v1", left.geometry, right.geometry))
            items = [episode(audit, rules, item, *body[item.article]) for item in (left, right)]
            if all(item["masked_choices"] is not None for item in items):
                complete_marked_pairs[relation] += 1
            for item in items:
                marker_counts[item["marker_disposition"]] += 1
                marker_counts_by_relation[relation][item["marker_disposition"]] += 1
                if item["masked_choices"] is not None:
                    counts_by_role_and_native_order[relation]["first" if item["native_role_first"] else "second"] += 1
                r, m, s = tiles(item, pair_key, config["questions_in_semantic_order"][relation])
                check_tile(r, s, m)
                readers.extend(r)
                masks.extend(m)
                labels.extend(s)
    if pair_count != config["source_audit"]["expected_natural_pairs"] or len(readers) != 4 * len(selected):
        raise ArithmeticError("source assembly did not preserve every registered pair")
    if len({r["id"] for r in readers}) != len(readers) or len(labels) != len(readers):
        raise ArithmeticError("rendered rows do not have unique exact scorekeeper counts")
    out.mkdir(mode=0o700)
    sha_visible = write_rows(out, "reader-visible.jsonl", readers)
    sha_mask = write_rows(out, "reader-marker-masked.jsonl", masks)
    sha_labels = write_rows(out, "scorer-labels.jsonl", labels)
    return {"protocol": config["protocol"], "protocol_sha256": PROTOCOL,
            "source_audit": config["source_audit"], "source_pairs": pair_count, "source_articles": len(selected),
            "literal_reader_rows": len(readers), "exact_marker_mask_reader_rows": len(masks),
            "exact_marker_mask_source_items": len(masks) // 4,
            "exact_marker_mask_complete_natural_pairs_by_family": {k: complete_marked_pairs[k] for k in rules["semantic_relations"]},
            "marker_disposition_counts": dict(marker_counts),
            "marker_disposition_by_family": {k: dict(v) for k, v in marker_counts_by_relation.items()},
            "masked_source_items_by_canonical_role_and_native_order": {k: dict(v) for k,v in counts_by_role_and_native_order.items()},
            "private_files_sha256": {"reader-visible.jsonl": sha_visible, "reader-marker-masked.jsonl": sha_mask,
                                     "scorer-labels.jsonl": sha_labels},
            "materializer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_scoring_performed": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--private-out", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Generated complement, tile, known marker-coordinate and invalid marker fixtures passed")
        return
    if not (args.source and args.private_out and args.receipt):
        parser.error("expected archived source and separate private reader and count-receipt outputs")
    result = run(args.source.resolve(), args.private_out)
    with args.receipt.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
