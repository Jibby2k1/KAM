"""Inspect tokenizer-derived padding costs on label-free frozen candidate banks."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

from transformers import AutoTokenizer

BATCH = 128


def allocation(order, lengths, round_multiple):
    active, padded, widths = 0, 0, set()
    for start in range(0, len(order), BATCH):
        group = [lengths[key] for key in order[start:start + BATCH]]
        used = max(group)
        width = (used + round_multiple - 1) // round_multiple * round_multiple
        active += sum(group)
        padded += width * len(group)
        widths.add(width)
    return {"useful_tokens": active, "allocated_tokens": padded, "distinct_padded_widths": len(widths)}


def main(args):
    dense = runpy.run_path(str(args.replay))
    with gzip.open(args.banks, "rb") as source:
        bank = json.load(source)
    assert sha256(args.banks.read_bytes()).hexdigest() == args.fingerprint
    texts, _ = dense["content_map"](bank)
    reference_order = sorted(texts, key=lambda key: (len(texts[key].split()), key))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    started = perf_counter()
    lengths = {}
    for start in range(0, len(reference_order), 1024):
        keys = reference_order[start:start + 1024]
        batch = tokenizer([texts[key] for key in keys], padding=False, truncation=False)
        lengths.update(zip(keys, map(len, batch["input_ids"]), strict=True))
    tokenize_seconds = perf_counter() - started
    assert min(lengths.values()) > 0 and max(lengths.values()) <= 512
    token_order = sorted(texts, key=lambda key: (lengths[key], key))
    policies = {
        "published_word_sorted": allocation(reference_order, lengths, 1),
        "exact_token_sorted": allocation(token_order, lengths, 1),
        "token_sorted_multiple_8": allocation(token_order, lengths, 8),
        "token_sorted_multiple_16": allocation(token_order, lengths, 16),
    }
    total = policies["published_word_sorted"]["allocated_tokens"]
    for row in policies.values():
        row["fractional_pad_work_saved_against_published"] = (total - row["allocated_tokens"]) / total
    receipt = {"protocol": "kam-gtr-label-free-padding-audit-v1", "candidate_bank_sha256": args.fingerprint,
               "unique_texts": len(texts), "median_tokens": median(lengths.values()), "max_tokens": max(lengths.values()),
               "cpu_untimed_input_labels_opened": 0, "cpu_tokenization_seconds": tokenize_seconds, "policies": policies}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(receipt, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("fingerprint")
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
