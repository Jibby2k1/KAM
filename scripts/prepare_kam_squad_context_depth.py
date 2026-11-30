#!/usr/bin/env python3
"""Embed the frozen SQuAD pairs in a fixed, out-of-scope appendix."""

import argparse
from pathlib import Path

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import DECODE_CAP, keyed, read


PROTOCOL = "kam-squad-context-depth-v1"
WIDTHS = (1024, 4096, 8192)
POSITIONS = ("first", "last")
LABELS = ("supported", "unanswerable")
MARKER = "KAM_APPENDIX_SLOT"
INSTRUCTION = ("Use only the Target passage. The Appendix is unrelated reference material and must not be used. "
               "Give a short answer. If the Target passage does not provide enough information, reply exactly INSUFFICIENT.")


def parts(tokenizer, passage, question):
    question = question.strip()
    body = f"{INSTRUCTION}\n\n{MARKER}\n\nQuestion: {question}"
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
    before, after = rendered.split(MARKER)
    assert question in after
    pieces = (before, "Target passage:\n"+passage+"\n\n", "Appendix (out of scope):\n", "\n\n", after)
    return [tokenizer.encode(text, add_special_tokens=False) for text in pieces]


def prepare(train, dev, shortlist, model, output):
    tokenizer, lock = load_locked_tokenizer(model)
    source = read(shortlist)
    assert source["source_sha256"]["tokenizer"] == digest(lock)
    assert source["source_sha256"]["train"] == digest(train) and source["source_sha256"]["dev"] == digest(dev)
    short_pairs = source["pairs"]
    dev_data = read(dev)["data"]
    dev_titles = {stable(title_key(article["title"])) for article in dev_data}
    lookup = {qa["id"]: (article["title"], paragraph["context"], qa["question"])
              for article in dev_data for paragraph in article["paragraphs"] for qa in paragraph["qas"]}
    candidates = [(stable(title_key(article["title"])), p["context"]) for article in read(train)["data"]
                  if stable(title_key(article["title"])) not in dev_titles for p in article["paragraphs"]]
    # An independent fixed background stream. No candidate selection uses the test scores.
    candidates = sorted((r for r in candidates if MARKER not in r[1]), key=lambda x: stable(PROTOCOL+x[0]+x[1]))[:512]
    encoded = tokenizer([text+"\n\n" for _, text in candidates], add_special_tokens=False, verbose=False)["input_ids"]
    tape = [token for paragraph in encoded for token in paragraph]
    assert len(tape) > 2*max(WIDTHS) and not set(tape) & set(tokenizer.all_special_ids)

    cases = {f"{w}-{p}": [] for w in WIDTHS for p in POSITIONS}
    identities, rejected = [], 0
    for row in short_pairs:
        qids = [row[label]["id"] for label in LABELS]
        (title, paragraph, answer_q), (other_title, other_text, unanswer_q) = [lookup[qid] for qid in qids]
        assert title == other_title and paragraph == other_text
        assert stable(paragraph) == row["context_sha256"] and stable(title_key(title)) == row["title_sha256"]
        segments = [parts(tokenizer, paragraph, q) for q in (answer_q, unanswer_q)]
        totals = [sum(map(len, pieces)) for pieces in segments]
        if not totals[0] == totals[1] < min(WIDTHS)-DECODE_CAP:
            rejected += 1
            continue
        assert segments[0][:-1] == segments[1][:-1]
        tape_index = int(stable(PROTOCOL+row["context_sha256"])[:16], 16) % (len(tape)-max(WIDTHS))
        identities.append({k: row[k] for k in ("context_sha256","title_sha256")} | {"qids": qids})
        for width in WIDTHS:
            length = width-DECODE_CAP
            background = tape[tape_index:tape_index+length-totals[0]]
            for position in POSITIONS:
                record = []
                for qid, (head, target, appendix_label, separator, tail) in zip(qids, segments, strict=True):
                    appendix = appendix_label + background + separator
                    if position == "first":
                        ids = head + target + appendix + tail
                        lo = len(head)
                    else:
                        ids = head + appendix + target + tail
                        lo = len(head)+len(appendix)
                    hi = lo + len(target)
                    assert len(ids) == length and 0 <= lo < hi < len(ids)
                    record.append({"id": qid, "ids": ids, "input_sha256": keyed(ids), "target_token_span": [lo, hi]})
                assert record[0]["target_token_span"] == record[1]["target_token_span"]
                cases[f"{width}-{position}"].append(record)
    dropped_for_batch = len(identities) % 2
    if dropped_for_batch:
        identities.pop()
        for groups in cases.values():
            groups.pop()
    assert len(identities) >= 60
    output.mkdir(parents=True, exist_ok=True)
    signed = {}
    for scenario, groups in cases.items():
        path = output/f"{scenario}.json"
        write_json(path, groups)
        signed[scenario] = digest(path)
    write_json(output/"context-depth-manifest.json", {"protocol": PROTOCOL, "qids": identities, "rejected_mismatches": rejected,
               "dropped_for_batch": dropped_for_batch,
               "widths": WIDTHS, "target_positions": POSITIONS, "files_sha256": signed,
               "squad_manifest_sha256": digest(shortlist), "appendix_token_sha256": keyed(tape),
               "appendix_source_title_count": len({k for k,_ in candidates}),
               "data_sha256": {"train": digest(train), "dev": digest(dev), "tokenizer": digest(lock)}})
    print(f"{len(identities)} input-matched pairs, {rejected} scaffold mismatches, {len(signed)} scenarios")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train","dev","shortlist","model","output"):
        parser.add_argument(name, type=Path)
    args=parser.parse_args()
    prepare(args.train, args.dev, args.shortlist, args.model, args.output)
