#!/usr/bin/env python3
"""Freeze publisher-train QuALITY articles disjoint from the earlier dev panel."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

from transformers import AutoTokenizer

PROTOCOL = "kam-quality-smollm2-native-v1"
MODEL_REVISION = "31b70e2e869a7173562077fd711b654946d38674"
WEIGHT_SHA256 = "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8"
CONFIG_SHA256 = "994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea"
TOK_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TOKEN_CONFIG_SHA256 = "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"
OPTIONS = ("A", "B", "C", "D")
PARTITION = {"dev": 4, "test": 12}
BUCKETS = ((2048, 4096), (4097, 8192))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def dump(path, record):
    path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def rows(release, partition):
    name = f"QuALITY.v1.0.1.htmlstripped.{partition}"
    return [json.loads(line) for line in release.read(name).splitlines() if line.strip()]


def norm_digest(article):
    return sha(" ".join(article.casefold().split()).encode())


def render(tokenizer, article, question, options, order):
    text = "Read the article and choose the answer to the question. Reply with A, B, C, or D.\n\n"
    text += f"Article:\n{article}\n\nQuestion: {question}\n\n"
    text += "\n".join(f"{key}. {options[i]}" for key, i in zip(OPTIONS, order, strict=True))
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True) + "Choice:"
    tokens = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
    for label, token in zip(OPTIONS, label_ids(tokenizer), strict=True):
        extended = tokenizer.encode(prompt + " " + label, add_special_tokens=False, verbose=False)
        assert extended == tokens + [token], label
    return tokens


def label_ids(tokenizer):
    tokens = [tokenizer.encode(" " + label, add_special_tokens=False, verbose=False) for label in OPTIONS]
    assert all(len(row) == 1 for row in tokens) and len({row[0] for row in tokens}) == len(OPTIONS)
    return [row[0] for row in tokens]


def freeze(source, tokenizer, prior):
    with zipfile.ZipFile(source) as release:
        development = rows(release, "dev")
        training = rows(release, "train")
    seen_ids = {str(row["article_id"]) for row in development}
    seen_text = {norm_digest(row["article"]) for row in development}
    assert {row["article_id"] for row in prior["selected"]} <= seen_ids
    articles, questions = {}, defaultdict(list)
    excluded = set()
    for row in training:
        aid = str(row["article_id"])
        content = row["article"].strip()
        if aid in seen_ids or norm_digest(content) in seen_text:
            excluded.add(aid)
            continue
        assert articles.setdefault(aid, content) == content
        questions[aid].extend(row["questions"])
    all_orders = [[(i + r) % 4 for i in range(4)] for r in range(4)]
    reservations = set()
    selected = {split: [] for split in PARTITION}
    inputs = {split: [] for split in PARTITION}
    for low, high in BUCKETS:
        found = []
        for aid in sorted(articles, key=lambda a: sha(f"{PROTOCOL}/article/{a}".encode())):
            article = articles[aid]
            text_id = norm_digest(article)
            if aid in reservations or text_id in reservations:
                continue
            width = len(tokenizer.encode(article, add_special_tokens=False, verbose=False))
            if width < low - 768 or width >= high:
                continue
            local = {}
            for q in sorted(questions[aid], key=lambda r: sha(f"{PROTOCOL}/question/{r['question_unique_id']}".encode())):
                hard = int(q["difficult"])
                assert hard in (0, 1)
                if hard in local:
                    continue
                options = [value.strip() for value in q["options"]]
                if len(set(options)) != 4 or not all(options):
                    continue
                prompt = [render(tokenizer, article, q["question"], options, order) for order in all_orders]
                lengths = [len(row) for row in prompt]
                if not all(low <= width <= high for width in lengths):
                    continue
                ident = q["question_unique_id"]
                answer = int(q["gold_label"]) - 1
                assert 0 <= answer < 4
                short = [render(tokenizer, "", q["question"], options, order) for order in all_orders]
                local[hard] = ({"id": ident, "article_id": aid, "article_sha256": text_id, "answer": answer,
                                "hard": hard, "orders": all_orders, "bucket": f"{low}-{high}", "lengths": lengths},
                               {"id": ident, "full": prompt, "short": short})
                if len(local) == 2:
                    break
            if len(local) == 2:
                reservations.update((aid, text_id))
                found.append([local[0], local[1]])
            if len(found) == sum(PARTITION.values()):
                break
        assert len(found) == sum(PARTITION.values()), (low, high, len(found))
        start = 0
        for split, size in PARTITION.items():
            for pair in found[start:start + size]:
                for row, prompt in pair:
                    selected[split].append(row)
                    inputs[split].append(prompt)
            start += size
    all_ids = [row["id"] for split in selected.values() for row in split]
    assert len(all_ids) == len(set(all_ids))
    return selected, inputs, {"dev_articles_excluded": len(seen_ids), "train_overlap_articles_excluded": len(excluded),
                              "train_articles_considered": len(articles)}


def main(args):
    for name, digest in (("tokenizer.json", TOK_SHA256), ("tokenizer_config.json", TOKEN_CONFIG_SHA256)):
        assert file_sha(args.model / name) == digest
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    selected, inputs, stats = freeze(args.publisher, tokenizer, json.loads(args.prior.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for split in PARTITION:
        input_path = args.output / (split + "-inputs.json")
        dump(input_path, {"options": label_ids(tokenizer), "inputs": inputs[split]})
        dump(args.output / (split + "-manifest.json"), {
            "protocol": PROTOCOL, "model_revision": MODEL_REVISION, "weights_sha256": WEIGHT_SHA256,
            "model_config_sha256": CONFIG_SHA256, "tokenizer_sha256": TOK_SHA256,
            "tokenizer_config_sha256": TOKEN_CONFIG_SHA256, "split": split, "publisher_split": "train",
            "publisher_zip_sha256": file_sha(args.publisher), "earlier_dev_manifest_sha256": file_sha(args.prior),
            "selection": stats, "inputs_sha256": file_sha(input_path), "selected": selected[split]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "publisher", "prior", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
