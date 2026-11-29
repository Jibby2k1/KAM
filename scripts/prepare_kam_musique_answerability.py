#!/usr/bin/env python3
"""Freeze disjoint native MuSiQue-Full answerability pairs and their Llama inputs."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import doc_keys, read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer
from prepare_kam_musique_lexical_challenge import paragraph, question_key

PROTOCOL = "kam-musique-native-answerability-v1"
DEPTHS = (4, 3, 2)
WIDTHS = (4096, 8192)
PER_DEPTH = 48
MINIMUM = 16
CLASSES = ("present", "missing")
PASSAGE_TOKENS = 160


def member(archive, split):
    source = f"data/musique_full_v1.0_{split}.jsonl"
    digest_ = sha256()
    rows = []
    with archive.open(source) as stream:
        for line in stream:
            digest_.update(line)
            rows.append(json.loads(line))
    return rows, digest_.hexdigest()


def collect_native_pairs(rows, excluded_ids):
    pairs = defaultdict(dict)
    for row in rows:
        if row["id"] not in excluded_ids:
            label = row["answerable"]
            assert isinstance(label, bool) and label not in pairs[row["id"]]
            pairs[row["id"]][label] = row
    assert all(set(p) == {False, True} and p[False]["question"] == p[True]["question"] for p in pairs.values())
    return pairs


def freeze(archive_path, source_receipt, training_path, allowed_documents, transfer_path, lexical_path, native_path, out):
    assert digest(archive_path) == read(source_receipt)["archive_sha256"]
    training, docs, transfer, lexical = map(read, (training_path, allowed_documents, transfer_path, lexical_path))
    assert docs["training_manifest_sha256"] == digest(training_path)
    assert lexical["endpoint_training_sha256"] == digest(training_path)
    with gzip.open(native_path, "rt") as stream:
        previous = json.load(stream)
    previous_evidence = lexical["fixture"]["4096"]["questions"]
    previous_transfer = transfer["fixture"]["4096"]["questions"]
    excluded_ids = {q["id"] for q in (*previous_evidence, *previous_transfer, *previous["rows"], *training["questions"])}
    prior_docs = {d for r in (*previous_evidence, *previous_transfer) for d in (
        *r["support_ids"], *r.get("premise_source_ids", ()), r["foil_id"])}
    prior_titles = {t for r in previous_evidence for t in r["premise_title_sha256"]}
    excluded_text = {q["question_sha256"] for q in training["questions"]}
    blocked_hashes = set(docs["document_key_hashes"])
    with ZipFile(archive_path) as archive:
        rows, source_sha = member(archive, "train")
        dev, dev_sha = member(archive, "dev")
    for row in (*dev, *rows):
        if row["id"] in excluded_ids:
            excluded_text.add(question_key(row["question"]))
            for item in row["paragraphs"]:
                doc = paragraph(item)
                if item["is_supporting"] or doc["id"] in prior_docs:
                    prior_docs.add(doc["id"])
                    prior_titles.add(stable(doc_keys(doc)[1]))
    dev_ids = {row["id"] for row in dev}
    assert dev_ids.isdisjoint(r["id"] for r in rows)
    candidates, counters = defaultdict(list), {depth: Counter() for depth in DEPTHS}
    for pair in collect_native_pairs(rows, excluded_ids).values():
        pos, neg = pair[True], pair[False]
        steps = pos["question_decomposition"]
        depth = len(steps)
        if depth not in DEPTHS or question_key(pos["question"]) in excluded_text:
            continue
        counters[depth]["fresh_pair"] += 1
        if len(pos["paragraphs"]) != 20 or len(neg["paragraphs"]) != 20:
            counters[depth]["different_native_pool_size"] += 1
            continue
        pos_docs, neg_docs = ([paragraph(d) for d in row["paragraphs"]] for row in (pos, neg))
        supports = [pos_docs[s["paragraph_support_idx"]] for s in steps]
        assert all(pos["paragraphs"][s["paragraph_support_idx"]]["is_supporting"] for s in steps)
        neg_ids = {item["id"] for item in neg_docs}
        missing = [i for i, doc in enumerate(supports) if doc["id"] not in neg_ids]
        if len(missing) != 1 or missing[0] == depth-1:
            continue
        counters[depth]["one_earlier_missing_terminal_retained"] += 1
        titles = sorted({stable(doc_keys(doc)[1]) for doc in supports})
        if any(d["id"] in prior_docs for d in supports) or not prior_titles.isdisjoint(titles):
            continue
        counters[depth]["support_disjoint_from_prior"] += 1
        if any(not blocked_hashes.isdisjoint(stable(x) for x in doc_keys(doc)) for doc in (*pos_docs, *neg_docs)):
            continue
        counters[depth]["all_native_documents_disjoint_from_training"] += 1
        shared = len({item["id"] for item in pos_docs} & neg_ids)
        family = re.sub(r"#\d+", "<earlier-answer>", steps[-1]["question"].casefold()).strip(" ?.")
        excluded_fill = sorted({pos["answer"], *pos["answer_aliases"], *(s["answer"] for s in steps)} - {""})
        candidates[depth].append({"id": pos["id"], "question": pos["question"], "depth": depth, "family": stable(family),
            "present": pos_docs, "missing": neg_docs, "support_ids": [d["id"] for d in supports],
            "support_titles": titles, "removed_step": missing[0], "shared_native_documents": shared,
            "support_checks": [{"doc": d["id"], "literals": [s["answer"]] if i < depth-1 else
                sorted({s["answer"], pos["answer"], *pos["answer_aliases"]} - {""})}
                for i, (d, s) in enumerate(zip(supports, steps, strict=True))],
            "fill_terms": [value for value in excluded_fill if len(value) >= 3]})
    cases, used_titles, used_questions = [], set(), set()
    for depth in DEPTHS:
        ranked = sorted(candidates[depth], key=lambda r: (-r["shared_native_documents"], stable(PROTOCOL+r["id"])))
        for row in ranked:
            wording = question_key(row["question"])
            if not used_titles.isdisjoint(row["support_titles"]) or wording in used_questions:
                continue
            cases.append(row)
            used_titles.update(row["support_titles"])
            used_questions.add(wording)
            counters[depth]["chosen"] += 1
            if counters[depth]["chosen"] == 2 * PER_DEPTH:
                break
    out.mkdir(parents=True, exist_ok=True)
    report = {"protocol": PROTOCOL, "publisher_split": "train", "publisher_archive_sha256": digest(archive_path),
              "train_member_sha256": source_sha, "dev_member_sha256": dev_sha,
              "evidence_training_sha256": digest(training_path), "training_documents_sha256": digest(allowed_documents),
              "prior_fixtures_sha256": list(map(digest, (transfer_path, lexical_path, native_path))),
              "counts": counters, "eligible": all(c["chosen"] >= MINIMUM for c in counters.values())}
    write_json(out / "eligibility.json", report)
    if report["eligible"]:
        write_json(out / "native-pairs.json", report | {"cases": cases})


def pack(root, out, *, depths=DEPTHS, per_depth=PER_DEPTH):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    source, audits = out / "native-pairs.json", out / "eligibility.json"
    data = read(source)
    assert data["protocol"] == PROTOCOL and data["eligible"]
    def excerpt(d):
        tokens = tokenizer.encode(display(d), add_special_tokens=False, truncation=True, max_length=PASSAGE_TOKENS)
        return tokenizer.decode(tokens)

    cases = []
    for row in data["cases"]:
        visible = {name: {d["id"]: excerpt(d) for d in row[name]} for name in CLASSES}
        if all(any(literal(term, visible["present"][test["doc"]]) for term in test["literals"])
               for test in row["support_checks"]):
            cases.append(row | {"excerpts": visible})
    eligible = Counter(r["depth"] for r in cases)
    keep_per_depth = min(per_depth, *(eligible[d] for d in depths))
    write_json(out / "input-eligibility.json", {"protocol": PROTOCOL, "visible_support_by_depth": eligible,
        "eligible": keep_per_depth >= MINIMUM, "frozen_per_depth": keep_per_depth})
    if keep_per_depth < MINIMUM:
        return
    cases = [r for depth in depths for r in [x for x in cases if x["depth"] == depth][:keep_per_depth]]
    supports = {d for c in cases for d in c["support_ids"]}
    pool = {d["id"]: d for c in cases for field in CLASSES for d in c[field] if d["id"] not in supports}
    filler_ids = sorted(pool, key=lambda key: stable(PROTOCOL+key))
    filler_tokens = {k: tokenizer.encode(display(d)+"\n\n", add_special_tokens=False, truncation=True, max_length=192)
                     for k,d in pool.items()}
    marker = "__ADDITIONAL_REFERENCE_PASSAGES__"
    result = {width: [] for width in WIDTHS}
    manifest = []
    for row in cases:
        native = {d["id"] for name in CLASSES for d in row[name]}
        prefix = int(stable(PROTOCOL+row["id"])[:8], 16) % len(pool)
        filler, used = [], []
        for key in filler_ids[prefix:]+filler_ids[:prefix]:
            if key in native or any(literal(term, display(pool[key])) for term in row["fill_terms"]):
                continue
            filler.extend(filler_tokens[key])
            used.append(key)
            if len(filler) >= max(WIDTHS):
                break
        assert len(filler) >= max(WIDTHS)
        before = {}
        for status in CLASSES:
            excerpts = [row["excerpts"][status][d["id"]] for d in row[status]]
            context = "\n\n".join(excerpts)
            labels = ("The passages contain enough evidence.", "At least one required piece of evidence is missing.")
            if status == "missing":
                labels = labels[::-1]
            for expected, order in enumerate((labels, labels[::-1])):
                text = ("Use only the passages below. Decide whether they jointly contain enough evidence to answer the question. "
                    "Reply with A or B.\n\nQuestion: "+row["question"]+"\n\nPassages:\n"+context+
                    "\n\nAdditional passages:\n"+marker+"\n\nA. "+order[0]+"\nB. "+order[1]+"\n\nChoice:")
                rendered = tokenizer.apply_chat_template([{"role":"user", "content":text}], tokenize=False,
                                                         add_generation_prompt=True)
                head, tail = (tokenizer.encode(s, add_special_tokens=False) for s in rendered.split(marker))
                before[status] = len(head)
                for width in WIDTHS:
                    assert len(head)+len(tail) < width
                    tokens = head + filler[:width-len(head)-len(tail)] + tail
                    assert len(tokens) == width
                    result[width].append({"id": row["id"]+"@"+status, "family": row["family"], "expected": expected, "ids": tokens})
        manifest.append({k: row[k] for k in ("id", "family", "depth", "removed_step", "shared_native_documents",
                         "support_ids", "support_titles", "missing_steps", "terminal_missing") if k in row}
            | {"native_prefix_tokens": before,
            "native_document_ids": {name: [d["id"] for d in row[name]] for name in CLASSES}, "supplemental_ids": used})
    fixtures = {}
    for width, prompts in result.items():
        path = out / f"answerability-{width}.json"
        write_json(path, prompts)
        fixtures[str(width)] = digest(path)
    write_json(out / "manifest.json", {k: v for k,v in data.items() if k != "cases"} | {
        "eligibility_sha256": digest(audits), "raw_cases_sha256": digest(source),
        "tokenizer_sha256": digest(tokenizer_path), "input_sha256": fixtures, "token_cap_per_native_passage": PASSAGE_TOKENS,
        "input_eligibility_sha256": digest(out / "input-eligibility.json"), "cases": manifest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    for argument in ("archive", "source_receipt", "training", "training_documents", "transfer", "lexical", "native", "out"):
        frozen.add_argument(argument, type=Path)
    packed = commands.add_parser("pack")
    packed.add_argument("root", type=Path)
    packed.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.archive,a.source_receipt,a.training,a.training_documents,a.transfer,a.lexical,a.native,a.out)
    else:
        pack(a.root, a.out)
