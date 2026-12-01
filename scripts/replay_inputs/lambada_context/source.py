"""Qualify the pinned LAMBADA test and produce count-only and private token artifacts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from unicodedata import normalize

from transformers import AutoTokenizer
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
PINNED = {
    "default-test.parquet": "99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7",
    "openai-test.jsonl": "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    "lambada_openai.yaml": "96dee2fe378666b6b5411958a25ad5c83f5b43eb6b3c830f4b0fd485f9adb6a5",
    "upstream_huggingface.py": "56d215b8f713d7579f9c7b58a9b8771b09c88e0e4fb8d1b6dd9068033b614b80",
    "upstream_model.py": "b8b1db336e168b53d9ca808fe837d5bf8943d9dca76a14cf747e4f3a22d50545",
    "upstream_metrics.py": "f4794761c3f53fc036336e79c65dca355ea26a8d4cb00b27155ea2ab4846dbb2",
    "upstream_utils.py": "bf4c2b9690c653f40319b8e9e92c4da5905b70d3662de4eff81377b223a04739",
}
WIDTHS = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")


def normalized(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def source_rows():
    assert all(digest(ROOT / name) == want for name, want in PINNED.items())
    mirror = pq.read_table(ROOT / "default-test.parquet")
    assert mirror.schema.names == ["text"] and mirror.num_rows == 5153
    official = [json.loads(line) for line in (ROOT / "openai-test.jsonl").read_bytes().splitlines()]
    assert len(official) == 5153 and all(set(row) == {"text"} for row in official)
    text = mirror.column("text").to_pylist()
    assert text == [row["text"] for row in official]
    return text


def harness_pair(text, tokenizer):
    words = text.split(" ")
    context = " ".join(words[:-1])
    target = " " + words[-1]
    assert context and words[-1]
    end_spaces = len(context) - len(context.rstrip())
    if end_spaces:
        target = context[-end_spaces:] + target
        context = context[:-end_spaces]
    # The pinned HFLM defaults delegate special tokens to this tokenizer.
    assert not context.startswith(tokenizer.bos_token)
    ids = tokenizer.encode(context)
    whole = tokenizer.encode(context + target)
    assert len(ids) > 0 and len(whole) > len(ids) and whole[:len(ids)] == ids
    assert tokenizer.decode(whole, clean_up_tokenization_spaces=False) == text
    return ids, whole[len(ids):]


def prepare(tokenizer_root, tokenizer_seal, output):
    tokenizer_pins = json.loads(tokenizer_seal.read_bytes())["tokenizer_sha256"]
    assert tokenizer_pins and all(digest(tokenizer_root / n) == h for n, h in tokenizer_pins.items())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    texts = source_rows()
    wire, group_map, group_index = [], {}, {}
    width, targets, contexts, buckets = [], [], [], {}
    for i, text in enumerate(texts):
        context, target = harness_pair(text, tokenizer)
        text_key = normalized(text)
        component = group_index.setdefault(text_key, i)
        group_map[str(i)] = component
        wire.append({"id": i, "context": context, "target": target})
        target_size, context_size = len(target), len(context)
        input_size = context_size + target_size - 1
        width.append(input_size)
        targets.append(target_size)
        contexts.append(context_size)
        ceiling = next(n for n in WIDTHS if n >= input_size)
        bucket = buckets.setdefault(ceiling, {"ceiling": ceiling, "rows": 0, "max_target_tokens": 0})
        bucket["rows"] += 1
        bucket["max_target_tokens"] = max(bucket["max_target_tokens"], target_size)

    assert len({int(row["context"][0] == tokenizer.bos_token_id) for row in wire}) == 1
    output.mkdir(mode=0o700)
    private_path = output / "private-held.json"
    group_path = output / "private-groups.json"
    write(private_path, wire)
    write(group_path, group_map)
    fit_lengths = [len(normalized(text).split()) for text in texts]
    assert min(fit_lengths) >= 3
    source_receipt = {
        "study": "E164", "dataset_revision": "900124bf3b8235c6daf21033af9948b3f07346c4",
        "harness_revision": "d6de81643928d653435c431bae19945d41d32520",
        "source_pins": PINNED, "stack_tokenizer_file_pins": tokenizer_pins,
        "rows": len(texts), "exact_order_cross_reader_rows": len(texts),
        "exact_word_boundary_token_reconstructions": len(texts),
        "groups": len(group_index), "book_identifiers_available": False,
        "grouping": "exact NFKC casefold ordered full text, whitespace collapsed",
        "target_tokens": sum(targets),
        "target_token_histogram": dict(Counter(targets)),
        "input_context_le_32": sum(n <= 32 for n in contexts),
        "input_context_gt_32": sum(n > 32 for n in contexts),
        "physical_inputs_min_median_max": [min(width), median(width), max(width)],
        "width_buckets": [buckets[k] for k in sorted(buckets)],
        "prepend_bos_token": wire[0]["context"][0] == tokenizer.bos_token_id,
        "held_wire_sha256": digest(private_path), "group_map_sha256": digest(group_path),
        "protocol_sha256": digest(ROOT / "PROTOCOL.md"),
    }
    write(output / "source-receipt.json", source_receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.tokenizer, args.tokenizer_seal, args.output)
