#!/usr/bin/env python3
"""Count eligible native QASPER prompts without running a reader or releasing text."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from audit_kam_natural_data import digest, stable, words
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key


REPLY = ("Answer the question using only the article. Give a short answer. If the article "
         "does not provide enough information, reply exactly INSUFFICIENT.")
WIDTHS = (4096, 8192)
DECODE_RESERVE = 64
PROTOCOL = "kam-qasper-native-open-feasibility-v1"
TARGETS = {"native_unanswerable": 128, "supported_multi": 128, "supported_single": 128}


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


def audit_split(tokenizer, papers, reserved_titles, reserved_questions, fit_title_hashes, select):
    counts = Counter()
    unique = defaultdict(set)
    candidates = defaultdict(list)
    for paper_id, paper in papers.items():
        if normalize(paper["title"]) in reserved_titles or stable(title_key(paper["title"])) in fit_title_hashes:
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
        questions = [q for q in paper["qas"] if stable(normalize(q["question"])) not in reserved_questions]
        counts["reserved_question_surfaces"] += len(paper["qas"]) - len(questions)
        rendered = [prompt(tokenizer, article, question["question"]) for question in questions]
        tokenized = tokenizer(rendered, add_special_tokens=False, truncation=False,
                              verbose=False)["input_ids"] if rendered else []
        for question, tokens in zip(questions, tokenized, strict=True):
            length = len(tokens)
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
            if select and length + DECODE_RESERVE <= max(WIDTHS):
                group = None
                if "unanimous_unanswerable" in flags:
                    group = "native_unanswerable"
                elif "unique_text_support" in flags:
                    group = ("supported_multi" if "requires_multiple_mapped_paragraphs" in flags
                             else "supported_single")
                if group is not None:
                    candidates[group].append({"paper_id": paper_id, "question_id": question["question_id"],
                                              "question_surface_sha256": stable(normalize(question["question"])),
                                              "input_sha256": stable(json.dumps(tokens, separators=(",", ":"))),
                                              "input_tokens": length})
    summary = {"source_papers": len(papers), "questions_by_rule": dict(sorted(counts.items())),
               "papers_by_rule": {k: len(v) for k, v in sorted(unique.items())}}
    return summary, candidates


def fit_exclusions(evidence_manifest, generation_manifest, musique):
    evidence = json.loads(evidence_manifest.read_bytes())
    generation = json.loads(generation_manifest.read_bytes())
    questions = {r["question_sha256"] for r in evidence["questions"]}
    titles = {key for r in evidence["questions"] for key in r["evidence_title_sha256"]}
    generation_ids = {r["id"] for r in generation["cases"]}
    seen = set()
    fingerprint = sha256()
    with ZipFile(musique) as publisher, publisher.open("data/musique_full_v1.0_train.jsonl") as stream:
        for line in stream:
            fingerprint.update(line)
            row = json.loads(line)
            if row["answerable"] and row["id"] in generation_ids:
                seen.add(row["id"])
                questions.add(stable(normalize(row["question"])))
                titles.update(stable(title_key(p["title"])) for p in row["paragraphs"])
    assert seen == generation_ids and fingerprint.hexdigest() == generation["gold_member_sha256"]
    return titles, questions


def freeze_sample(candidates, targets=TARGETS, protocol=PROTOCOL):
    result = {}
    used_papers, used_surfaces = set(), set()
    for group, count in targets.items():
        ranked = sorted(candidates[group], key=lambda r: (stable(f"{protocol}:{group}:{r['paper_id']}"),
                                                         stable(f"{protocol}:{group}:{r['question_id']}")))
        selected = []
        for row in ranked:
            paper = row["paper_id"]
            surface = row["question_surface_sha256"]
            if paper in used_papers or surface in used_surfaces:
                continue
            used_papers.add(paper)
            used_surfaces.add(surface)
            selected.append(row)
            if len(selected) == count:
                break
        assert len(selected) == count, (group, len(selected), count)
        result[group] = selected
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dev", type=Path)
    parser.add_argument("prior_split", type=Path)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence-fit", required=True, type=Path)
    parser.add_argument("--generation-fit", required=True, type=Path)
    parser.add_argument("--musique", required=True, type=Path)
    parser.add_argument("--selection-output", required=True, type=Path)
    args = parser.parse_args()
    train, dev = (read_split(args.train_dev, split) for split in ("train", "dev"))
    prior = read_split(args.prior_split, "test")
    assert not (train.keys() & dev.keys() or train.keys() & prior.keys() or dev.keys() & prior.keys())
    tokenizer, lock = load_locked_tokenizer(args.model_root)
    fit_titles, fit_questions = fit_exclusions(args.evidence_fit, args.generation_fit, args.musique)
    results = {}
    for name, split, excluded in (("development", dev, (prior, train)), ("prospective", train, (prior, dev))):
        titles = {normalize(p["title"]) for other in excluded for p in other.values()}
        questions = {stable(normalize(q["question"])) for other in excluded for p in other.values() for q in p["qas"]}
        results[name], candidates = audit_split(tokenizer, split, titles, questions | fit_questions, fit_titles,
                                                name == "prospective")
    inputs = {"train_dev_sha256": digest(args.train_dev), "test_sha256": digest(args.prior_split),
              "tokenizer_sha256": digest(lock), "tokenizer_config_sha256": digest(lock.with_name("tokenizer_config.json")),
              "evidence_fit_sha256": digest(args.evidence_fit), "generation_fit_sha256": digest(args.generation_fit),
              "musique_sha256": digest(args.musique)}
    write_json(args.output, {"protocol": PROTOCOL, "cohorts": results, "inputs": inputs,
                             "decode_reserve": DECODE_RESERVE})
    write_json(args.selection_output, {"protocol": "kam-qasper-native-open-8k-selection-v1",
                                       "feasibility_sha256": digest(args.output), "width": max(WIDTHS),
                                       "decode_reserve": DECODE_RESERVE, "cohorts": freeze_sample(candidates)})


if __name__ == "__main__":
    main()
