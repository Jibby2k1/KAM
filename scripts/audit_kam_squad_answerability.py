#!/usr/bin/env python3
"""Audit same-context SQuAD 2.0 answerability pairs by prompt length."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import fit_exclusions, normalize, prompt
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import keyed, read


PROTOCOL = "kam-squad2-length-matched-answerability-v1"


def audit(tokenizer, source, train_titles, excluded_titles, excluded_queries):
    counts = Counter()
    matching = []
    titles = set()
    for article in source["data"]:
        name = title_key(article["title"])
        title = stable(name)
        counts["articles"] += 1
        if title in excluded_titles or (train_titles is not None and title in train_titles):
            counts["excluded_articles"] += 1
            continue
        titles.add(title)
        for section in article["paragraphs"]:
            counts["paragraphs"] += 1
            context = section["context"]
            groups = defaultdict(list)
            for q in section["qas"]:
                label = q["is_impossible"]
                surface = stable(normalize(q["question"]))
                if surface in excluded_queries:
                    counts["excluded_queries"] += 1
                    continue
                if label:
                    assert not q["answers"]
                elif not q["answers"] or any(
                        context[a["answer_start"]:a["answer_start"]+len(a["text"])] != a["text"] for a in q["answers"]):
                    counts["unsupported_offsets"] += 1
                    continue
                groups[label].append((q, surface))
            if not groups[True] or not groups[False]:
                continue
            counts["mixed_label_paragraphs"] += 1
            by_label = {}
            for label, group in groups.items():
                text = [prompt(tokenizer, context, r["question"]) for r, _ in group]
                ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
                lengths = defaultdict(list)
                for (r, surface), tokens in zip(group, ids, strict=True):
                    lengths[len(tokens)].append({"id": r["id"], "surface_sha256": surface,
                                                 "token_sha256": keyed(tokens), "ids": tokens,
                                                 "answers": [a["text"] for a in r["answers"]]})
                by_label[label] = lengths
            overlap = by_label[True].keys() & by_label[False].keys()
            if not overlap:
                continue
            counts["exact_length_mixed_paragraphs"] += 1
            eligible = [n for n in overlap if 256 < n <= 8192-64]
            if not eligible:
                continue
            counts["exact_length_paragraphs_supported_by_ragged_reader"] += 1
            candidates = []
            for n in eligible:
                for yes in by_label[False][n]:
                    for no in by_label[True][n]:
                        if yes["surface_sha256"] != no["surface_sha256"]:
                            candidates.append((yes, no, n))
            if not candidates:
                continue
            supported, unanswerable, size = min(candidates, key=lambda pair: stable(PROTOCOL+pair[0]["id"]+pair[1]["id"]))
            matching.append({"title_sha256": title, "context_sha256": stable(context),
                             "input_tokens": size, "supported": supported, "unanswerable": unanswerable})
    counts["eligible_articles"] = len({r["title_sha256"] for r in matching})
    counts["eligible_context_pairs"] = len(matching)
    return titles, matching, counts


def choose(rows, count=80):
    per_title = defaultdict(list)
    for r in rows:
        per_title[r["title_sha256"]].append(r)
    for group in per_title.values():
        group.sort(key=lambda r: stable(PROTOCOL+r["context_sha256"]))
    ranked = [(i, stable(PROTOCOL+title), r) for title, group in per_title.items() for i, r in enumerate(group)]
    ordered = [r for _, _, r in sorted(ranked, key=lambda cell: cell[:2])]
    chosen, contexts, queries = [], set(), set()
    for r in ordered:
        context = r["context_sha256"]
        surfaces = {r[key]["surface_sha256"] for key in ("supported", "unanswerable")}
        if context in contexts or queries & surfaces:
            continue
        chosen.append(r)
        contexts.add(context)
        queries |= surfaces
        if len(chosen) >= count:
            break
    return sorted(chosen[:len(chosen)//2*2], key=lambda r: (r["input_tokens"], r["context_sha256"]))


def build(args):
    tokenizer, token_file = load_locked_tokenizer(args.model_root)
    titles, queries = fit_exclusions(args.evidence_fit, args.generation_fit, args.musique)
    prior_questions = {r["question_surface_sha256"] for group in read(args.qasper)["cases"].values() for r in group}
    queries |= prior_questions
    train_titles, _, train = audit(tokenizer, read(args.train), None, titles, queries)
    _, dev_rows, dev = audit(tokenizer, read(args.dev), train_titles, titles, queries)
    pairs = choose(dev_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output/"squad-pairs.json"
    write_json(raw, pairs)
    public = [{k: ({v: a for v, a in x.items() if v not in {"ids", "answers"}} if isinstance(x, dict) else x)
               for k, x in r.items()} for r in pairs]
    write_json(args.output/"squad-transfer-manifest.json", {"protocol": PROTOCOL,
               "train_audit": train, "dev_audit": dev, "pairs": public, "reader_fixture_sha256": digest(raw),
               "source_sha256": {k: digest(p) for k, p in {
                   "train": args.train, "dev": args.dev, "evidence_fit": args.evidence_fit,
                   "generation_fit": args.generation_fit, "musique": args.musique, "qasper": args.qasper,
                   "tokenizer": token_file, "tokenizer_config": token_file.with_name("tokenizer_config.json")}.items()}})
    print(dict(train), dict(dev), "frozen", len(pairs), "articles", len({r["title_sha256"] for r in pairs}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "dev", "model_root", "evidence_fit", "generation_fit", "musique", "qasper", "output"):
        cli.add_argument(field, type=Path)
    build(cli.parse_args())
