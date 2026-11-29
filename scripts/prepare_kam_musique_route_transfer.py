#!/usr/bin/env python3
"""Move full native MuSiQue bridge passages to two unseen displacements."""
import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import member
from prepare_kam_musique_endpoint_pairs import candidate
from prepare_kam_musique_lexical_challenge import paragraph
from prepare_kam_route_position_training import SHIFTS, reorder, training_span


PROTOCOL = "kam-route-position-native-transfer-v1"
WIDTH = 8192
BLOCK = 64
PER_LINK = 32
OFFSET = {"early": 0, "shifted": 512, "far": 1536}


def prepare(root, work, archive):
    source = work / "musique-lexical-challenge-train-v2"
    path = source / "manifest.json"
    native, authority = map(read, (path, work / "musique-publisher-source.json"))
    assert native["publisher_split"] == "train" and authority["archive_sha256"] == digest(archive)
    assert native["publisher_receipt_sha256"] == digest(work / "musique-publisher-source.json")
    assert native["endpoint_training_sha256"] == digest(work / "evidence-manifest.json")
    assert all(x not in SHIFTS for x in (OFFSET["shifted"], OFFSET["far"]))
    tokenizer, lock = load_locked_tokenizer(root)
    assert digest(lock) == native["tokenizer_sha256"]
    with ZipFile(archive) as release:
        records, sha = member(release, "train")
    assert sha == native["source_member_sha256"] == authority["member_sha256"]["train"]
    rows = {r["id"]: r for r in records if r["answerable"]}
    tokens = source / f"challenge-{WIDTH}.json"
    panel = native["fixture"][str(WIDTH)]
    assert digest(tokens) == panel["sha256"]
    raw = read(tokens)["original"]
    pairs = {a["id"]: (a, b) for a, b in zip(raw[::2], raw[1::2], strict=True)
             if a["id"] == b["id"] and (a["expected"], b["expected"]) == (0, 1)}
    assert len(pairs) == len(panel["questions"]) == 128
    selected = [row for link in (False, True) for row in sorted(
        (r for r in panel["questions"] if r["anchored_foil"] == link), key=lambda r: stable(PROTOCOL + r["id"]))[:PER_LINK]]
    assert len(selected) == 2 * PER_LINK and all(r["depth"] == 2 for r in selected)
    prompts, questions = {key: [] for key in OFFSET}, []
    for old in selected:
        row = rows[old["id"]]
        q = candidate(row)
        assert q and q["hops"] == 2 and stable(q["family"]) == old["family"]
        earlier, gold = q["evidence"]
        distractors = (paragraph(p) for p in row["paragraphs"] if not p["is_supporting"])
        docs = {doc["id"]: doc for doc in distractors}
        foil = docs[old["foil_id"]]
        assert earlier["id"] in old["premise_source_ids"] and gold["id"] in old["support_ids"]
        reconstructed = {"id": old["id"], "question": q["question"], "anchor": q["anchor"],
                         "answers": q["answers"], "earlier": earlier, "gold": gold, "foil": foil}
        pair = pairs[old["id"]]
        exact = training_span(tokenizer, reconstructed, pair, width=WIDTH, max_shift=max(OFFSET.values()))
        start, stop = exact["span"]
        targets = {}
        for location, shift in OFFSET.items():
            target = sorted({(i + shift) // BLOCK for ids in exact["mentions"] for i in ids if (i + shift) // BLOCK > 0})
            assert target and max(target) < WIDTH // BLOCK - 2
            targets[location] = target
            for item in pair:
                original = item["ids"]
                moved = reorder(original, exact["span"], shift)
                assert len(moved) == WIDTH and Counter(moved) == Counter(original)
                assert moved[:start] == original[:start] and moved[stop+shift:] == original[stop+shift:]
                assert moved[start+shift:stop+shift] == original[start:stop]
                prompts[location].append(item | {"ids": moved})
        assert all(not (set(targets[a]) & set(targets[b])) for a, b in (("early", "shifted"), ("early", "far"), ("shifted", "far")))
        questions.append({"id": old["id"], "family": old["family"], "linked": old["anchored_foil"],
                          "bridge_blocks": targets, "token_span": exact["span"]})
    out = work / "musique-route-transfer"
    out.mkdir(exist_ok=True)
    inputs = out / "inputs.json"
    write_json(inputs, prompts)
    write_json(out / "manifest.json", {"protocol": PROTOCOL, "width": WIDTH, "offsets": OFFSET,
        "parent_fixture_sha256": digest(path), "position_plan_sha256": digest(work / "route-position-training.json"),
        "inputs_sha256": digest(inputs), "native_train_member_sha256": sha, "questions": questions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "archive"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.work, args.archive)
