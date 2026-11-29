#!/usr/bin/env python3
"""Count eligible native QASPER prompts without running a reader or releasing text."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile

from audit_kam_natural_data import digest, words
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer


REPLY = ("Answer the question using only the article. Give a short answer. If the article "
         "does not provide enough information, reply exactly INSUFFICIENT.")
WIDTHS = (4096, 8192)
DECODE_RESERVE = 64


def normalize(value):
    return " ".join(words(value))


def read_split(archive, name):
    member = f"qasper-{name}-v0.3.json"
    with tarfile.open(archive, mode="r:gz") as package:
        with package.extractfile(member) as source:
            return json.load(source)


def native_content(paper):
    paragraphs = [paper["abstract"]]
    opening = f"{paper['title']}\n\nAbstract\n{paper['abstract']}"
    sections = [opening]
    for section in paper["full_text"]:
        texts = section["paragraphs"]
        paragraphs.extend(texts)
        sections.append("\n".join([section["section_name"] or "Body", *texts]))
    return paragraphs, "\n\n".join(sections)


def prompt(tokenizer, article, question):
    message = {"role": "user", "content": f"{REPLY}\n\nArticle:\n{article}\n\nQuestion: {question}"}
    return tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True)


def span_in(alias, text):
    return f" {alias} " in f" {text} "


def annotation_flags(question, paragraphs, index, title):
    notes = [row["answer"] for row in question["answers"]]
    if not notes:
        return ("no_annotations",)
    if all(note["unanswerable"] for note in notes):
        return ("unanimous_unanswerable",)
    if any(note["unanswerable"] for note in notes):
        return ("mixed_answerability",)
    if any(note["yes_no"] is not None for note in notes):
        return ("includes_binary_annotation",)

    flags = ["open_answerable"]
    locations = [[index.get(normalize(text), []) for text in note["evidence"]] for note in notes]
    complete = [tuple(group[0] for group in note) for note in locations
                if note and all(len(group) == 1 for group in note)]
    if not complete:
        return tuple(flags)
    flags.append("unique_text_support")
    if min(len(set(note)) for note in complete) >= 2:
        flags.append("requires_multiple_mapped_paragraphs")
    if len(complete) != len(notes) or any(not note["extractive_spans"] for note in notes):
        return tuple(flags)

    aliases = {normalize(span) for note in notes for span in note["extractive_spans"]}
    if any(len(alias.split()) < 2 for alias in aliases):
        return tuple(flags)
    removed = {slot for note in complete for slot in note}
    removed_text = [paragraphs[slot] for slot in sorted(removed)]
    headings_and_query = [normalize(title), normalize(question["question"])]
    kept_text = headings_and_query + [text for slot, text in enumerate(paragraphs) if slot not in removed]
    if all(any(span_in(alias, text) for text in removed_text) for alias in aliases) and not any(
        span_in(alias, text) for alias in aliases for text in kept_text
    ):
        flags.append("literal_deletion_candidate")
    return tuple(flags)


def audit_split(tokenizer, papers, reserved_titles, reserved_questions):
    counts = Counter()
    unique = defaultdict(set)
    for paper_id, paper in papers.items():
        if normalize(paper["title"]) in reserved_titles:
            counts["reserved_title_papers"] += 1
            continue
        paragraphs, article = native_content(paper)
        texts = [normalize(text) for text in paragraphs]
        headings = " ".join(section["section_name"] or "" for section in paper["full_text"])
        index = defaultdict(list)
        for slot, text in enumerate(texts):
            if text:
                index[text].append(slot)
        content_identity = f"{paper['title']} {headings}"
        questions = [q for q in paper["qas"] if normalize(q["question"]) not in reserved_questions]
        counts["reserved_question_surfaces"] += len(paper["qas"]) - len(questions)
        rendered = [prompt(tokenizer, article, question["question"]) for question in questions]
        tokenized = tokenizer(rendered, add_special_tokens=False, return_length=True, truncation=False,
                              verbose=False)["length"] if rendered else []
        for question, length in zip(questions, tokenized, strict=True):
            flags = annotation_flags(question, texts, index, content_identity)
            counts["questions"] += 1
            for flag in flags:
                counts[flag] += 1
                unique[flag].add(paper_id)
                for width in WIDTHS:
                    if length + DECODE_RESERVE <= width:
                        key = f"{flag}_fits_{width}"
                        counts[key] += 1
                        unique[key].add(paper_id)
    return {"source_papers": len(papers), "questions_by_rule": dict(sorted(counts.items())),
            "papers_by_rule": {k: len(v) for k, v in sorted(unique.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dev", type=Path)
    parser.add_argument("prior_split", type=Path)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train, dev = (read_split(args.train_dev, split) for split in ("train", "dev"))
    prior = read_split(args.prior_split, "test")
    assert not (train.keys() & dev.keys() or train.keys() & prior.keys() or dev.keys() & prior.keys())
    tokenizer, lock = load_locked_tokenizer(args.model_root)
    results = {}
    for name, split, excluded in (("development", dev, (prior, train)), ("prospective", train, (prior, dev))):
        titles = {normalize(p["title"]) for other in excluded for p in other.values()}
        questions = {normalize(q["question"]) for other in excluded for p in other.values() for q in p["qas"]}
        results[name] = audit_split(tokenizer, split, titles, questions)
    write_json(args.output, {"protocol": "kam-qasper-native-open-feasibility-v1", "cohorts": results,
                             "inputs": {"train_dev_sha256": digest(args.train_dev),
                                        "test_sha256": digest(args.prior_split),
                                        "tokenizer_sha256": digest(lock),
                                        "tokenizer_config_sha256": digest(lock.with_name("tokenizer_config.json"))},
                             "decode_reserve": DECODE_RESERVE})


if __name__ == "__main__":
    main()
