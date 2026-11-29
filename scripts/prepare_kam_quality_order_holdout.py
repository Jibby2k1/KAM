#!/usr/bin/env python3
"""Freeze an article-disjoint QuALITY panel for one-forward slot calibration."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_quality_native import ENTRY, MAX_LENGTH, MIN_LENGTH, PROTOCOL as DEV_PROTOCOL, render


PROTOCOL = "kam-quality-single-order-calibration-v1"
ARTICLES = 64
TRAIN_ENTRY = ENTRY.removesuffix("dev") + "train"
ORDERS = [[(index + offset) % 4 for index in range(4)] for offset in range(4)]


def normalized(text):
    return re.sub(r"\s+", " ", text.casefold()).strip()


def member(release, name):
    key, = (n for n in release.namelist() if Path(n).name == name and not n.startswith("__MACOSX/"))
    with release.open(key) as source:
        return [json.loads(line) for line in source if line.strip()]


def prepare(root, archive, dev_manifest, excluded_manifests, out):
    dev = read(dev_manifest)
    previous = [entry for path in excluded_manifests for entry in read(path)["selected"]]
    assert dev["protocol"] == DEV_PROTOCOL and dev["publisher_sha256"] == digest(archive)
    tokenizer, tok = load_locked_tokenizer(root)
    assert digest(tok) == dev["tokenizer_sha256"]
    with ZipFile(archive) as release:
        training = member(release, TRAIN_ENTRY)
        published_dev = member(release, ENTRY)
    assert len({str(row["article_id"]) for row in published_dev}) == dev["source_article_count"]
    avoid_articles = {str(r["article_id"]) for r in (*published_dev, *previous)}
    avoid_text = {stable(normalized(r["article"])) for r in (*published_dev, *training)
                  if str(r["article_id"]) in avoid_articles}
    avoid_questions = {normalized(q["question"]) for r in published_dev for q in r["questions"]}
    avoid_ids = {r["id"] for r in previous}
    panels, counters = defaultdict(list), Counter()
    for row in training:
        article_id, article = str(row["article_id"]), row["article"].strip()
        fingerprint = stable(normalized(article))
        if article_id in avoid_articles or fingerprint in avoid_text:
            counters["excluded_article"] += 1
            continue
        panels[article_id].extend((fingerprint, article, record) for record in row["questions"])

    panels_out, prompt_rows = [], []
    articles_used, texts_used, questions_used, qids_used = set(), set(), set(), set()
    for article_id in sorted(panels, key=lambda x: stable(PROTOCOL + x)):
        hard_bins = {False: None, True: None}
        fingerprint, first_article, _ = panels[article_id][0]
        if fingerprint in texts_used:
            counters["duplicate_article"] += 1
            continue
        for hash_, article, r in sorted(panels[article_id], key=lambda v: stable(PROTOCOL + v[2]["question_unique_id"])):
            assert hash_ == fingerprint and article == first_article
            assert r["difficult"] in (0, 1)
            hard = bool(r["difficult"])
            question, qid = r["question"], r["question_unique_id"]
            normalized_question = normalized(question)
            if hard_bins[hard] is not None or qid in avoid_ids or qid in qids_used:
                continue
            if normalized_question in avoid_questions or normalized_question in questions_used:
                continue
            options = [opt.strip() for opt in r["options"]]
            gold = int(r["gold_label"]) - 1
            if not all(options) or len(set(options)) != 4:
                counters["invalid_options"] += 1
                continue
            assert len(options) == 4 and 0 <= gold < 4
            first = render(tokenizer, article, question, options, ORDERS[0])
            if not MIN_LENGTH <= len(first) <= MAX_LENGTH:
                counters["ineligible_width"] += 1
                continue
            full = [first] + [render(tokenizer, article, question, options, order) for order in ORDERS[1:]]
            if any(len(prompt) != len(first) for prompt in full):
                counters["different_rotation_width"] += 1
                continue
            if any(v and (v[0]["id"] == qid or v[2] == normalized_question) for v in hard_bins.values()):
                continue
            metadata = {"id": qid, "article_id": article_id, "article_sha256": fingerprint, "hard": hard,
                        "answer": gold, "orders": ORDERS, "lengths": [len(prompt) for prompt in full]}
            hard_bins[hard] = (metadata, {"id": qid, "full": full}, normalized_question)
            if all(hard_bins.values()):
                break
        if not all(hard_bins.values()):
            continue
        for meta, prompts, text in hard_bins.values():
            panels_out.append(meta)
            prompt_rows.append(prompts)
            questions_used.add(text)
            qids_used.add(meta["id"])
        articles_used.add(article_id)
        texts_used.add(fingerprint)
        if len(articles_used) == ARTICLES:
            break
    out.mkdir(parents=True, exist_ok=True)
    eligible = len(articles_used) == ARTICLES and len(qids_used) == 2*ARTICLES
    write_json(out / "eligibility.json", {"protocol": PROTOCOL, "articles": len(articles_used),
                "questions": len(qids_used), "eligible": eligible, "exclusions": counters})
    if not eligible:
        return
    inputs = out / "quality-inputs.json"
    write_json(inputs, prompt_rows)
    write_json(out / "quality-manifest.json", {"protocol": PROTOCOL, "source_member": TRAIN_ENTRY,
        "publisher_sha256": digest(archive), "parent_manifest_sha256": digest(dev_manifest),
        "excluded_manifest_sha256": [digest(p) for p in excluded_manifests], "tokenizer_sha256": digest(tok),
        "inputs_sha256": digest(inputs), "exclusions": counters, "selected": panels_out})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "dev_manifest", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--exclude", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    prepare(args.root, args.archive, args.dev_manifest, args.exclude, args.out)
