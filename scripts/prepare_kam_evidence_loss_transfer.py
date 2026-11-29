#!/usr/bin/env python3
"""Freeze a native 2Wiki transfer panel separate from evidence-loss training."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

from audit_kam_natural_data import stable, words
from audit_kam_twowiki_link_capacity import EXPECTED_SOURCE, TYPES, question_key
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import PROTOCOL as TRAIN_PROTOCOL, ROLES, doc_keys, read
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import load_locked_tokenizer, tokenize_retrieval
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-evidence-loss-twowiki-v1"
PER_COHORT = 64
WIDTHS = (4096, 8192)


def audit_training(source, fit, output):
    train = read(fit)
    assert train["protocol"] == TRAIN_PROTOCOL and train["source_sha256"] == digest(source)
    pending = {v for row in train["questions"] for v in (*row["support_ids"], row["foil_id"], *row["filler_ids"])}
    keys, remaining = set(), set(pending)
    for row in dataset(source):
        for doc in documents(row).values():
            if doc["id"] in remaining:
                keys.update(doc_keys(doc))
                remaining.remove(doc["id"])
        if not remaining:
            break
    assert not remaining, len(remaining)
    write_json(output, {"protocol": PROTOCOL, "training_manifest_sha256": digest(fit), "source_sha256": digest(source),
        "documents": len(pending), "ids": sorted(pending), "document_key_hashes": sorted(stable(v) for v in keys)})


def native(row):
    support, context = row["supporting_facts"], row["context"]
    return row | {"_id": row["id"], "type": "bridge", "level": "hard",
                  "supporting_facts": list(zip(support["title"], support["sent_id"], strict=True)),
                  "context": list(zip(context["title"], context["sentences"], strict=True))}


def freeze(source, archive, train, audit, work, *, reserve_fixture=None, per_cohort=PER_COHORT):
    train_spec, tokens = map(read, (train, audit))
    assert tokens["training_manifest_sha256"] == digest(train)
    history = json.loads(gzip.decompress(archive.read_bytes()))
    checksum = digest(source)
    assert checksum == EXPECTED_SOURCE == history["source_sha256"]
    data = pq.read_table(source).to_pylist()
    assert len(data) == len({r["id"] for r in data}) == 12576
    reserved = {v for study in history["history"].values() for v in study["ids"]}
    archive_titles = set(history["hotpot_title_hashes"])
    archive_words = set()
    for r in data:
        if r["id"] in reserved:
            archive_words.add(question_key(r["question"]))
            archive_titles.update(stable(title_key(x)) for x in r["supporting_facts"]["title"])
    trained_docs = set(tokens["document_key_hashes"])
    trained_questions = {r["question_sha256"] for r in train_spec["questions"]}
    blocked = trained_docs | archive_titles
    previous_sha = None
    if reserve_fixture is not None:
        older = read(reserve_fixture)
        assert older["source_sha256"] == checksum and older["protocol"] == PROTOCOL
        used = {doc for f in older["fixture"].values() for row in f["questions"]
                for doc in (*row["support_ids"], row["foil_id"], *row["filler_ids"])}
        reserved.update(row["id"] for f in older["fixture"].values() for row in f["questions"])
        recovered = set()
        for row in data:
            if row["id"] in reserved:
                archive_words.add(question_key(row["question"]))
            for p in documents(native(row)).values():
                if p["id"] in used:
                    blocked.update(stable(k) for k in doc_keys(p))
                    recovered.add(p["id"])
        assert recovered == used
        previous_sha = digest(reserve_fixture)
    selected, bank, seen = [], {}, set()
    counts = Counter()
    for row in sorted(data, key=lambda r: stable(PROTOCOL + r["id"])):
        if row["id"] in reserved or question_key(row["question"]) in archive_words:
            continue
        parsed = native(row)
        docs = documents(parsed)
        usable = {title: doc for title, doc in docs.items() if blocked.isdisjoint(stable(x) for x in doc_keys(doc))}
        if len(bank) < 2200:
            support = set(row["supporting_facts"]["title"])
            for title, doc in usable.items():
                if title not in support and len(bank) < 2200:
                    bank[doc["id"]] = doc
        if row["type"] not in TYPES:
            continue
        q = stable(" ".join(words(row["question"])))
        if q in trained_questions or q in seen:
            continue
        case = candidate(parsed, docs, "dev")
        if case is None or any(case[k]["title"] not in usable for k in ROLES):
            continue
        linked = case["anchored_foil"]
        titles = {doc_keys(case[k])[1] for k in ROLES}
        if counts[linked] == per_cohort + 24 or len(titles) != len(ROLES) or not titles.isdisjoint(seen):
            continue
        case["distractors"] = [doc for doc in case["distractors"] if doc["title"] in usable]
        seen.update((*titles, q))
        selected.append(case)
        counts[linked] += 1
    print("2Wiki transfer candidates", dict(counts), "filler bank", len(bank))
    assert min(counts[True], counts[False]) >= per_cohort
    metadata = {"protocol": PROTOCOL, "source_sha256": checksum,
        "archived_reservations_sha256": digest(archive), "training_manifest_sha256": digest(train),
        "disjoint_doc_audit_sha256": digest(audit), "cases": selected, "filler_bank": list(bank.values())}
    if previous_sha is not None or per_cohort != PER_COHORT:
        metadata |= {"previous_fixture_sha256": previous_sha, "per_cohort": per_cohort}
    write_json(work / "twowiki-raw.json", metadata)


def encode(root, work):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    raw = read(work / "twowiki-raw.json")
    assert raw["protocol"] == PROTOCOL
    manifest = {}
    prior = None
    for width in WIDTHS:
        rows, cases = [], []
        for linked in (True, False):
            spec = raw | {"cases": [r for r in raw["cases"] if r["anchored_foil"] == linked]}
            r, c = tokenize_retrieval(tokenizer, spec, raw.get("per_cohort", PER_COHORT), context=width)
            rows.extend(r)
            cases.extend(c)
        identifiers = [r["id"] for r in cases]
        assert prior is None or identifiers == prior
        prior = identifiers
        inputs = work / f"twowiki-{width}.json"
        write_json(inputs, rows)
        manifest[str(width)] = {"sha256": digest(inputs), "questions": cases}
    write_json(work / "twowiki-manifest.json", {k: v for k, v in raw.items() if k not in ("cases", "filler_bank")} |
               {"tokenizer_sha256": digest(tokenizer_path), "fixture": manifest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, params, function in (("audit", ("source", "fit", "output"), audit_training),
                                   ("freeze", ("source", "archive", "train", "audit", "work"), freeze),
                                   ("encode", ("root", "work"), encode)):
        cli = sub.add_parser(mode)
        for arg in params:
            cli.add_argument(arg, type=Path)
        if mode == "freeze":
            cli.add_argument("--reserve-fixture", type=Path)
            cli.add_argument("--per-cohort", type=int, default=PER_COHORT)
        cli.set_defaults(fn=function, arguments=params)
    a = parser.parse_args()
    kwargs = dict(reserve_fixture=a.reserve_fixture, per_cohort=a.per_cohort) if a.mode == "freeze" else {}
    a.fn(*(getattr(a, arg) for arg in a.arguments), **kwargs)
