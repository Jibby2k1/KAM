#!/usr/bin/env python3
"""Lock mirrored endpoint supervision apart from the long-context evaluation panels."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_kam_natural_data import stable, words
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import CONTEXT, load_locked_tokenizer, tokenize_retrieval
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-evidence-loss-v1"
PER_COHORT = 64
ROLES = ("earlier", "gold", "foil")
LOSS_WEIGHT = .25


def read(path):
    return json.loads(path.read_bytes())


def doc_keys(doc):
    return doc["id"], title_key(doc["title"]), stable(" ".join(words(doc["body"])))


def exclusions(frozen, pools, manifests, replication_source):
    ids = set(frozen.read_text().split())
    qtext, keys = set(), set()
    for p in pools:
        raw = read(p)
        for row in raw["cases"]:
            ids.add(row["id"])
            qtext.add(stable(" ".join(words(row["question"]))))
            for doc in (*(row[k] for k in ROLES), *row["distractors"]):
                keys.update(doc_keys(doc))
        for doc in raw["filler_bank"]:
            keys.update(doc_keys(doc))
    replication = read(manifests[-1])
    assert digest(replication_source) == replication["source_sha256"]
    selected = {r["id"] for r in replication["questions"]}
    for row in dataset(replication_source):
        if row["_id"] in selected:
            qtext.add(stable(" ".join(words(row["question"]))))
            for doc in documents(row).values():
                keys.update(doc_keys(doc))
    for p in manifests:
        spec = read(p)
        groups = (spec["questions"],) if "questions" in spec else (
            group["questions"] for group in spec["fixture"].values())
        for group in groups:
            for row in group:
                ids.add(row["id"])
                keys.update((*row["support_ids"], row["foil_id"], *row["filler_ids"]))
    return ids, qtext, keys


def prepare(a):
    source_sha = digest(a.source)
    assert source_sha == read(a.manifest[1])["source_sha256"]
    ids, qtext, blocked = exclusions(a.reserve, a.pool, a.manifest, a.replication_source)
    tokenizer, tokenizer_path = load_locked_tokenizer(a.root)
    assert all(read(p)["tokenizer_sha256"] == digest(tokenizer_path) for p in a.manifest)
    counts, cases, bank = Counter(), [], {}
    used_titles, used_questions = set(), set(qtext)
    doc_index = {}
    for row in sorted(dataset(a.source), key=lambda r: stable(PROTOCOL + r["_id"])):
        if row["_id"] in ids:
            continue
        docs = documents(row)
        support = {name for name, _ in row["supporting_facts"]}
        permitted = {t: p for t, p in docs.items() if blocked.isdisjoint(doc_keys(p))}
        for title, doc in permitted.items():
            if title not in support and len(bank) < 2200:
                bank[doc["id"]] = doc
        if len(cases) >= 2 * (PER_COHORT + 40):
            if len(bank) == 2200:
                break
            continue
        chosen = candidate(row, docs, "train")
        if not chosen:
            continue
        linked = chosen["anchored_foil"]
        positive_and_foil = [chosen[k] for k in ROLES]
        titles = {title_key(p["title"]) for p in positive_and_foil}
        wording = stable(" ".join(words(row["question"])))
        if (counts[linked] >= PER_COHORT + 40 or len(titles) != len(ROLES) or titles & used_titles
                or wording in used_questions or any(p["title"] not in permitted for p in positive_and_foil)):
            continue
        chosen["distractors"] = [p for p in chosen["distractors"] if p["title"] in permitted]
        for doc in (*positive_and_foil, *chosen["distractors"]):
            doc_index[doc["id"]] = doc
        counts[linked] += 1
        cases.append(chosen)
        used_titles |= titles
        used_questions.add(wording)
    print("eligible training questions", dict(counts), "training-only filler index", len(bank), flush=True)
    assert min(counts[True], counts[False]) >= PER_COHORT
    assert len(bank) >= 400
    doc_index.update(bank)
    inputs, selected = [], []
    for linked in (True, False):
        raw = {"cases": [r for r in cases if r["anchored_foil"] == linked], "filler_bank": list(bank.values())}
        prompts, panel = tokenize_retrieval(tokenizer, raw, PER_COHORT, context=CONTEXT)
        inputs.extend(prompts)
        selected.extend(panel)
    questions = {r["id"]: r for r in cases}
    for row in selected:
        all_docs = (*row["support_ids"], row["foil_id"], *row["filler_ids"])
        assert row["id"] not in ids and all(blocked.isdisjoint(doc_keys(doc_index[i])) for i in all_docs)
        row["question_sha256"] = stable(" ".join(words(questions[row["id"]]["question"])))
        row["evidence_title_sha256"] = [stable(title_key(doc_index[i]["title"])) for i in all_docs[:3]]
    dest = a.work / "evidence-inputs.json"
    write_json(dest, inputs)
    write_json(a.work / "evidence-manifest.json", {
        "protocol": PROTOCOL, "width": CONTEXT, "loss_weight": LOSS_WEIGHT, "input_sha256": digest(dest),
        "source_sha256": source_sha, "replication_source_sha256": digest(a.replication_source),
        "tokenizer_sha256": digest(tokenizer_path), "excluded_question_ids": len(ids),
        "excluded_question_wordings": len(qtext), "excluded_document_keys": len(blocked),
        "pool_sha256": [digest(p) for p in a.pool], "eval_manifest_sha256": [digest(p) for p in a.manifest],
        "reserved_sha256": digest(a.reserve), "cohorts": dict(Counter(str(r["anchored_foil"]) for r in selected)),
        "questions": selected})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "source", "replication_source", "reserve"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pool", nargs="+", type=Path, required=True)
    parser.add_argument("--manifest", nargs=3, type=Path, required=True, metavar=("MUSIQUE", "HOTPOT", "REPLICATION"))
    prepare(parser.parse_args())
