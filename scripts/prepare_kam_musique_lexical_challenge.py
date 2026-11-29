#!/usr/bin/env python3
"""Size and freeze native MuSiQue evidence cases with lexically similar endpoints."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_kam_natural_data import stable, words
from audit_kam_evidence_loss_bridge_blocks import bridge_cover
from benchmark_kam_endpoint_lexical import MODES, features, fitted
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import ROLES, doc_keys, read
from prepare_kam_evidence_loss_intervention import LENGTHS, editable
from prepare_kam_long_sparse import display, tokenize_retrieval
from prepare_kam_musique_endpoint_pairs import candidate, literal
from prepare_kam_native_musique import canonical_paragraph
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-musique-lexical-challenge-v2"
GROUPS = tuple((depth, link) for depth in (4, 2) for link in (True, False))
MAX_PER_GROUP = 64
MIN_PER_GROUP = 16


def question_key(text):
    return stable(" ".join(words(text)))


def paragraph(item):
    return {"id": stable("\x1f".join(canonical_paragraph(item))),
            "title": item["title"], "body": item["paragraph_text"]}


def prior_question_rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as file:
            info = json.load(file)
        return [q for pair in info["pairs"] for q in pair["questions"]]
    obj = read(path)
    return obj["rows"] if "rows" in obj else obj["cases"]


def exclusions(source_rows, train, earlier, references):
    existing = [row for p in references for row in prior_question_rows(p)]
    ids = {row["id"] for row in (*existing, *train["questions"])}
    wording = {question_key(row["question"]) for row in existing}
    wording.update(row["question_sha256"] for row in train["questions"])
    keys = set()
    for row in source_rows:
        if row["id"] in ids:
            for part in row["paragraphs"]:
                if part["is_supporting"]:
                    keys.update(doc_keys(paragraph(part)))
    for path in earlier:
        pool = read(path)
        for case in pool["cases"]:
            for doc in (*(case[k] for k in ROLES), *case["distractors"]):
                keys.update(doc_keys(doc))
        for doc in pool["filler_bank"]:
            keys.update(doc_keys(doc))
    return ids, wording, keys


def visible(tokenizer, doc, limit=256):
    return tokenizer.decode(tokenizer.encode(display(doc), add_special_tokens=False,
                                              truncation=True, max_length=limit))


def challenge(options, held, q, earlier, correct, tokenizer, weights):
    e, g = visible(tokenizer, earlier), visible(tokenizer, correct)
    if not (literal(q["anchor"], g) and any(literal(a, g) for a in q["answers"])):
        return
    wq, we = words(q["question"]), words(e)
    true_features = features(wq, we, g)
    ranked = defaultdict(list)
    for opt in options:
        text = visible(tokenizer, opt)
        if any(literal(a, display(opt)) for a in q["answers"]):
            continue
        link = literal(q["anchor"], text)
        delta = true_features - features(wq, we, text)
        margins = {key: float(delta[:MODES[key]] @ w) for key, w in weights.items()}
        distance = abs(margins["question"]) + abs(margins["earlier"])
        ranked[link].append((distance, stable(PROTOCOL + opt["id"]), opt, margins))
    for link, rows in ranked.items():
        selected = sorted(rows, key=lambda row: row[:2])[:3]
        held[q["hops"], link].extend((q, earlier, correct, foil, margins)
                                     for _, _, foil, margins in selected)


def read_member(source, expected):
    opener = gzip.open if source.suffix == ".gz" else open
    observed = sha256()
    out = []
    with opener(source, "rb") as file:
        for line in file:
            observed.update(line)
            if line.strip():
                out.append(json.loads(line))
    assert observed.hexdigest() == expected
    return out


def prepare(root, work, source, native, references, *, publisher=None, dev=None, placed_after=None):
    tokenizer, tokenizer_path, train_path, train, weights = fitted(root, work)
    native_data = read(native)
    split = "train" if publisher else "dev"
    authority = native_data if not publisher else read(publisher)
    assert authority["member_sha256"]["dev"] == native_data["member_sha256"]["dev"]
    if publisher:
        assert authority["archive_sha256"] == native_data["source_sha256"]
        assert dev is not None
    member = authority["member_sha256"][split]
    rows = read_member(source, member)
    old_rows = read_member(dev, authority["member_sha256"]["dev"]) if dev else []
    ids, wordings, blocked = exclusions((*rows, *old_rows), train, references[-2:], [native, *references])
    if placed_after is not None:
        from kam_musique_placed_chain import PROTOCOL as placement_protocol, placed_chain

        assert publisher is not None
        previous = read(placed_after)
        assert previous["protocol"] == PROTOCOL and previous["source_member_sha256"] == member
        previous_cases = previous["fixture"]["4096"]["questions"]
        used_ids = {r["id"] for r in previous_cases}
        used_docs = {d for r in previous_cases for d in (*r["support_ids"], *r["premise_source_ids"], r["foil_id"], *r["filler_ids"])}
        ids |= used_ids
        for row in rows:
            if row["id"] in used_ids:
                wordings.add(question_key(row["question"]))
            for item in row["paragraphs"]:
                doc = paragraph(item)
                if doc["id"] in used_docs:
                    blocked.update(doc_keys(doc))
    audit = work / "evidence-train-documents.json"
    match = read(audit)
    assert match["training_manifest_sha256"] == digest(train_path)
    blocked_hash = set(match["document_key_hashes"])
    bank = {}
    eligible = defaultdict(list)

    def allowed(doc):
        keys = doc_keys(doc)
        return blocked.isdisjoint(keys) and blocked_hash.isdisjoint(stable(k) for k in keys)

    for row in sorted(rows, key=lambda r: stable(PROTOCOL + r["id"])):
        if row["id"] in ids or question_key(row["question"]) in wordings:
            continue
        options = []
        for p in row["paragraphs"]:
            if p["is_supporting"]:
                continue
            d = paragraph(p)
            if allowed(d):
                options.append(d)
                if len(bank) < 3000:
                    bank[d["id"]] = d
        q = candidate(row)
        if q is None or not all(map(allowed, q["evidence"])):
            continue
        support_titles = {title_key(d["title"]) for d in q["evidence"]}
        options = [d for d in options if title_key(d["title"]) not in support_titles]
        steps = q["evidence"][:-1]
        merged = steps[0] if len(steps) == 1 else {
            "id": stable(PROTOCOL + q["id"]), "title": steps[0]["title"],
            "body": ". ".join(visible(tokenizer, d, 76) for d in steps)}
        if literal(q["anchor"], visible(tokenizer, merged)):
            challenge(options, eligible, q, merged, q["evidence"][-1], tokenizer, weights)

    joined = {k: [] for k in GROUPS}
    used, seen, seen_words = set(), set(), set()
    pools = list(bank.values())
    bank_payload = {"filler_bank": pools}
    for group in GROUPS:
        for q, early, gold, foil, margins in eligible[group]:
            if len(joined[group]) == MAX_PER_GROUP:
                break
            titles = {title_key(d["title"]) for d in (*q["evidence"], foil)}
            key = question_key(q["question"])
            if not titles.isdisjoint(used) or q["id"] in seen or key in seen_words:
                continue
            raw = {"id": q["id"], "family": stable(q["family"]), "question": q["question"], "split": split,
                   "earlier": early, "gold": gold, "foil": foil, "anchor": q["anchor"], "answers": q["answers"],
                   "anchored_foil": group[1], "distractors": []}
            trial = bank_payload | {"cases": [raw]}
            pairs = {w: tokenize_retrieval(tokenizer, trial, 1, context=w) for w in LENGTHS}
            examples = {w: p[0] for w, p in pairs.items()}
            if placed_after is None:
                annotation = bridge_cover(tokenizer, raw, pairs[LENGTHS[0]][0])
                if not annotation["whole_mention_outside_first"]:
                    continue
                intervention = editable(tokenizer, raw, examples)
                if intervention is None:
                    continue
                info, edited = intervention
            else:
                intervention = placed_chain(tokenizer, raw, examples)
                if intervention is None:
                    continue
                aligned, info, edited = intervention
                pairs = {w: (aligned[w], make[1]) for w, make in pairs.items()}
            joined[group].append((q, pairs, info, edited, margins))
            used.update(titles)
            seen.add(q["id"])
            seen_words.add(key)
    balanced = {depth: min(len(joined[g]) for g in GROUPS if g[0] == depth) for depth in (2, 4)}
    name = "musique-lexical-challenge-train-v2" if publisher else "musique-lexical-challenge-dev-v2"
    out = work / ("musique-placed-chain" if placed_after is not None else name)
    out.mkdir(exist_ok=True)
    status = {"protocol": PROTOCOL, "source_member_sha256": member, "publisher_split": split,
              "publisher_receipt_sha256": digest(publisher) if publisher else None, "native_fixture_sha256": digest(native),
              "reference_sha256": list(map(digest, references)), "tokenizer_sha256": digest(tokenizer_path),
              "endpoint_training_sha256": digest(train_path), "training_document_audit_sha256": digest(audit),
              "excluded_ids": len(ids), "excluded_document_keys": len(blocked), "filler_bank": len(pools),
              "lexically_eligible": {str(k): len({item[0]["id"] for item in eligible[k]}) for k in GROUPS},
              "editable_and_title_disjoint": {str(k): len(joined[k]) for k in GROUPS},
              "count_per_link_by_depth": {str(d): n for d, n in balanced.items() if n >= MIN_PER_GROUP}}
    if placed_after is not None:
        status.update(protocol=placement_protocol, previous_challenge_sha256=digest(placed_after))
    write_json(out / "eligibility.json", status)
    print(status, flush=True)
    if not status["count_per_link_by_depth"]:
        return
    panel = {}
    for width in LENGTHS:
        items = [item for g in GROUPS if str(g[0]) in status["count_per_link_by_depth"]
                 for item in joined[g][:balanced[g[0]]]]
        labels = []
        payload = {"original": [], "earlier": [], "background": []}
        for q, pairs, edit, v, scores in items:
            case, = pairs[width][1]
            labels.append(case | {"depth": q["hops"], "spans": edit, "lexical_margins": scores,
                                  "premise_source_ids": [r["id"] for r in q["evidence"][:-1]],
                                  "premise_title_sha256": [stable(title_key(r["title"])) for r in q["evidence"][:-1]]})
            payload["original"].extend(pairs[width][0])
            for mode in ("earlier", "background"):
                payload[mode].extend(v[width][mode])
        f = out / f"challenge-{width}.json"
        write_json(f, payload)
        panel[str(width)] = {"sha256": digest(f), "questions": labels}
    write_json(out / "manifest.json", status | {"fixture": panel})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "source", "native"):
        cli.add_argument(name, type=Path)
    cli.add_argument("references", type=Path, nargs=3)
    cli.add_argument("--publisher", type=Path)
    cli.add_argument("--dev-member", type=Path)
    cli.add_argument("--placed-after", type=Path)
    a = cli.parse_args()
    assert (a.publisher is None) == (a.dev_member is None)
    prepare(a.root, a.work, a.source, a.native, a.references, publisher=a.publisher, dev=a.dev_member, placed_after=a.placed_after)
