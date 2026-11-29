#!/usr/bin/env python3
"""Pair genuine bridges and vary the late question and endpoint cues independently."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import doc_keys, read
from prepare_kam_long_sparse import MARKER, load_locked_tokenizer
from prepare_kam_musique_endpoint_pairs import candidate, literal
from prepare_kam_musique_lexical_challenge import paragraph, read_member, visible
from prepare_kam_musique_route_transfer import BLOCK, WIDTH
from prepare_kam_route_content_crossover import header_length

PROTOCOL = "kam-native-route-query-specificity-v1"
VIEWS = tuple(product(range(2), repeat=3))
BOOK_OFFSET = 191


def native_views(tokenizer, work, member):
    parent = work / "musique-route-transfer"
    spec, inputs = parent / "manifest.json", parent / "inputs.json"
    manifest = read(spec)
    assert manifest["inputs_sha256"] == digest(inputs) and manifest["width"] == WIDTH
    native = work / "musique-lexical-challenge-train-v2" / "manifest.json"
    assert manifest["parent_fixture_sha256"] == digest(native)
    native_spec = read(native)["fixture"][str(WIDTH)]
    selected = {row["id"]: row for row in native_spec["questions"]}
    parsed = {r["id"]: r for r in read_member(member, manifest["native_train_member_sha256"])
              if r["answerable"]}
    children = []
    for i, row in enumerate(manifest["questions"]):
        raw = parsed[row["id"]]
        item = candidate(raw)
        assert item and stable(item["family"]) == row["family"]
        bridge, answer = item["evidence"]
        distractors = {p["id"]: p for p in map(paragraph, raw["paragraphs"])}
        foil = distractors[selected[row["id"]]["foil_id"]]
        parts = [bridge, answer, foil]
        begin, end = row["token_span"]
        children.append(row | {"span": (begin, end), "source_index": i, "documents": set().union(
            *(doc_keys(doc) for doc in parts)), "question": item["question"], "anchor": item["anchor"],
            "answers": item["answers"], "visible": [visible(tokenizer, p) for p in parts]})
    early = read(inputs)["early"]
    for c in children:
        i = c.pop("source_index")
        two = early[2*i:2*i+2]
        assert all(r["id"] == c["id"] for r in two)
        start, end = c.pop("span")
        tagged = two[0]["ids"][start:end]
        assert two[1]["ids"][start:end] == tagged
        assert header_length(tokenizer, tagged) > 0 and literal(c["anchor"], tokenizer.decode(tagged))
        c["tagged"] = tagged
        c["offset"] = start % BLOCK
        c["relative_targets"] = [b - start // BLOCK for b in c["bridge_blocks"]["early"]]
        assert all(0 <= b <= (end-1)//BLOCK-start//BLOCK for b in c["relative_targets"])
    return children, digest(spec)


def compatible(a, b):
    if a["family"] == b["family"] or a["documents"] & b["documents"]:
        return False
    return all(not any(literal(x["anchor"], text) for text in [y["question"], *y["visible"]])
               for x, y in ((a, b), (b, a)))


def match_questions(questions, *, per_link=32):
    pairs = []
    for linked in (False, True):
        rows = sorted((r for r in questions if r["linked"] == linked), key=lambda r: stable(PROTOCOL + r["id"]))
        assert len(rows) == per_link and per_link % 2 == 0
        half = per_link // 2
        front, back = rows[:half], rows[half:]
        edges = [[j for j, b in sorted(enumerate(back),
                                      key=lambda item: (abs(len(a["tagged"])-len(item[1]["tagged"])),
                                                        stable(a["id"]+item[1]["id"])))
                  if compatible(a, b)] for a in front]
        assigned = {}

        def augment(i, seen):
            for j in edges[i]:
                if j in seen:
                    continue
                seen.add(j)
                if j not in assigned or augment(assigned[j], seen):
                    assigned[j] = i
                    return True
            return False

        for i in range(len(front)):
            augment(i, set())
        pairs.extend((front[i], back[j]) for j, i in sorted(assigned.items()))
    return pairs


def template(tokenizer, question, endpoints):
    instructions = ("Select the passage that answers the question. Use earlier evidence to identify the right"
                    " entity when it is available. Reply with A or B.\n\nOther passages:\n")
    ending = ("\n\nQuestion: " + question + "\n\nPassage A:\n" + endpoints[0] +
              "\n\nPassage B:\n" + endpoints[1] + "\n\nChoice:")
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": instructions + MARKER + ending}],
                                           tokenize=False, add_generation_prompt=True)
    left, right = prompt.split(MARKER)
    return [tokenizer.encode(p, add_special_tokens=False) for p in (left, right)]


def pack_pair(tokenizer, pair, books):
    a, b = pair
    pid = stable(PROTOCOL + ":" + a["id"] + ":" + b["id"])
    hashed = int(pid[:16], 16)
    slots = [26 + (hashed % 14), 62 + ((hashed >> 8) % 14)]
    before = [n * BLOCK for n in slots]
    slot_width = BLOCK * max((c["offset"]+len(c["tagged"])+BLOCK-1)//BLOCK for c in pair)
    for shift in range(len(books)):
        book = books[(hashed+shift) % len(books)]
        candidate_tokens = book["windows"][0][:WIDTH]
        decoded = tokenizer.decode(candidate_tokens)
        if all(not literal(c["anchor"], decoded) for c in pair):
            carrier = candidate_tokens
            break
    else:
        raise ValueError("No frozen reference carrier excluded both bridge anchors")
    assert len(carrier) == WIDTH and slot_width <= 6*BLOCK
    region = carrier[BOOK_OFFSET:BOOK_OFFSET+slot_width]
    bodies = [region[:c["offset"]] + c["tagged"] + region[c["offset"]+len(c["tagged"]):] for c in pair]
    assert all(len(body) == slot_width for body in bodies) and bodies[0] != bodies[1]
    tails = {}
    prefix = None
    for query, terminal in product(range(2), repeat=2):
        gold, foil = pair[terminal]["visible"][1:]
        for order, endpoints in enumerate(((gold, foil), (foil, gold))):
            left, tail = template(tokenizer, pair[query]["question"], endpoints)
            if prefix is None:
                prefix = left
            assert left == prefix
            tails[query, terminal, order] = tail
    tail_start = WIDTH - max(map(len, tails.values()))
    assert len(prefix) < before[0] and before[0]+slot_width < before[1]
    assert before[1]+slot_width < tail_start < WIDTH-2*BLOCK
    swapped = []
    block_targets = []
    for orientation in range(2):
        ids = carrier.copy()
        ids[:len(prefix)] = prefix
        for site, at in enumerate(before):
            ids[at:at+slot_width] = bodies[orientation ^ site]
        swapped.append(ids)
        block_targets.append([[slots[site]+r for r in pair[orientation ^ site]["relative_targets"]]
                              for site in range(2)])
    assert Counter(swapped[0]) == Counter(swapped[1])
    assert swapped[0][:before[0]] == swapped[1][:before[0]]
    assert swapped[0][before[0]+slot_width:before[1]] == swapped[1][before[0]+slot_width:before[1]]
    assert swapped[0][before[1]+slot_width:] == swapped[1][before[1]+slot_width:]
    prompts = {}
    for orientation, query, terminal in VIEWS:
        key = f"{orientation}{query}{terminal}"
        rows = []
        for order in range(2):
            actual = swapped[orientation].copy()
            tail = tails[query, terminal, order]
            actual[-len(tail):] = tail
            assert len(actual) == WIDTH and actual[:tail_start] == swapped[orientation][:tail_start]
            rows.append({"id": pid, "expected": order, "family": pair[query]["family"], "ids": actual})
        prompts[key] = rows
    meta = {"id": pid, "question_ids": [stable(c["id"]) for c in pair],
            "families": [c["family"] for c in pair], "linked": a["linked"], "site_tokens": before,
            "slot_width": slot_width, "earliest_tail_change": tail_start, "block_targets": block_targets,
            "carrier_sha256": stable(str(book["id"])), "body_tokens": [len(c["tagged"]) for c in pair]}
    return prompts, meta


def prepare(root, work, member):
    tokenizer, tokenizer_file = load_locked_tokenizer(root)
    questions, source_hash = native_views(tokenizer, work, member)
    files = work / "transfer-manifest.json", work / f"transfer-{WIDTH}.json"
    books_manifest, corpus = map(read, files)
    assert books_manifest["fixture"][str(WIDTH)]["sha256"] == digest(files[1])
    bags = sorted(corpus["pg19"], key=lambda b: stable(str(b["id"])))
    pairs = match_questions(questions)
    counts = Counter(a["linked"] for a, _ in pairs)
    assert len(pairs) >= 24 and min(counts[True], counts[False]) >= 12
    panels, cases = {f"{o}{q}{t}": [] for o,q,t in VIEWS}, []
    for pair in pairs:
        data, info = pack_pair(tokenizer, pair, bags)
        cases.append(info)
        for key in panels:
            panels[key].extend(data[key])
    output = work / "mu-route-query-specificity"
    output.mkdir(exist_ok=True)
    inputs, manifest = output / "inputs.json", output / "manifest.json"
    write_json(inputs, panels)
    write_json(manifest, {"protocol": PROTOCOL, "source_sha256": source_hash, "width": WIDTH,
        "inputs_sha256": digest(inputs), "carrier_manifest_sha256": digest(files[0]),
        "tokenizer_sha256": digest(tokenizer_file), "pairs": cases})
    print(f"Paired {len(pairs)} genuine bridges, {dict(counts)} by linkage.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "member"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.work, args.member)
