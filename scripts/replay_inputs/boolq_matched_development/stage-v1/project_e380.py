"""Frozen BoolQ source projection and private numeric geometry."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import stat
import unicodedata


STUDY = "kam-e380-official-boolq-dev-v1"
SOURCE_SHA = "ebc29ea3808c5c611672384b3de56e83349fe38fc1fe876fd29b674d81d0a80a"
SOURCE_BYTES, QUESTIONS = 2_238_726, 3_270
MODES = ("full", "title-only", "question-only")
WIDTHS = (64, 128, 256, 512, 1024, 2048)
BATCH = 8
QUESTION, TITLE, PASSAGE, ANSWER = "question", "title", "passage", "answer"
ANSWER_TOKENS = (" Yes", " No")
HERE = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(blob):
    return sha256(blob).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n").encode()


def write(path, value):
    blob = encode(value)
    with path.open("xb") as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(blob)
        output.flush()
        os.fsync(output.fileno())
    return digest(blob)


def read(path, limit, pin=None):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        mode = os.fstat(handle.fileno())
        require(stat.S_ISREG(mode.st_mode) and mode.st_uid == os.getuid() and not mode.st_mode & 0o077
                and 0 < mode.st_size <= limit, "unqualified private file")
        blob = handle.read(mode.st_size + 1)
    require(len(blob) == mode.st_size and (pin is None or digest(blob) == pin),
            "private input byte count or digest changed")
    return blob


def object_pairs(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate source or wire field")
    return result


def doc(path, limit, pin=None):
    blob = read(path, limit, pin)
    value = json.loads(blob, object_pairs_hook=object_pairs)
    require(encode(value) == blob, "noncanonical sealed JSON")
    return value, digest(blob)


def source(blob, size=SOURCE_BYTES, pin=SOURCE_SHA, n=QUESTIONS, *, grade=False):
    require(len(blob) == size and digest(blob) == pin and blob.endswith(b"\n"),
            "pinned author source differs")
    records = []
    for row in blob.decode("utf-8").split("\n")[:-1]:
        data = json.loads(row, object_pairs_hook=object_pairs)
        require(type(data) is dict and set(data) == {QUESTION, TITLE, PASSAGE, ANSWER}
                and type(data[ANSWER]) is bool
                and all(type(data[k]) is str and data[k].strip() and "\x00" not in data[k]
                        for k in (QUESTION, TITLE, PASSAGE)), "invalid author row")
        if not grade:
            del data[ANSWER]
        records.append(data)
    require(len(records) == n, "author row count disagrees")
    return records


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def components(rows):
    parent = list(range(len(rows)))
    seen = {}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, row in enumerate(rows):
        for field in (QUESTION, TITLE, PASSAGE):
            key = (field, normalized(row[field]))
            a, b = sorted((root(index), root(seen.setdefault(key, index))))
            parent[b] = a
    return [root(index) for index in range(len(rows))]


def prompt(row, mode):
    lines = ["Answer the question with Yes or No."]
    if mode != "question-only":
        lines.append("Title: " + row[TITLE])
    if mode == "full":
        lines.append("Passage: " + row[PASSAGE])
    lines.extend(("Question: " + row[QUESTION], "Answer:"))
    return "\n".join(lines)


def width(tokens):
    require(type(tokens) is list and 0 < len(tokens) <= WIDTHS[-1]
            and all(type(token) is int and 0 <= token < 128256 for token in tokens),
            "complete token vector exceeds pinned geometry")
    return next(w for w in WIDTHS if w >= len(tokens))


def lanes(rows, n=QUESTIONS):
    groups = {key: [] for key in product(MODES, WIDTHS)}
    coordinates = list(product(range(n), MODES))
    require(type(rows) is list and len(rows) == len(coordinates), "token row count disagrees")
    for row, (ordinal, mode) in zip(rows, coordinates, strict=True):
        require(type(row) is dict and set(row) == {"ordinal", "mode", "tokens"}
                and type(row["ordinal"]) is int and row["ordinal"] == ordinal and row["mode"] == mode,
                "noncanonical ordinal token row")
        groups[mode, width(row["tokens"])].append(row)
    for items in groups.values():
        items.sort(key=lambda row: (len(row["tokens"]), row["ordinal"]))
    return groups


def geometry(groups):
    return [{"mode": mode, "width": size, "rows": len(rows),
             "batches": (len(rows) + BATCH - 1) // BATCH}
            for (mode, size), rows in groups.items() if rows]


def tokenize(rows, tok):
    tokenize_text = lambda text: tok.encode(text, add_special_tokens=False)
    target = [tokenize_text(choice) for choice in ANSWER_TOKENS]
    require(all(len(item) == 1 for item in target) and target[0] != target[1]
            and type(tok.bos_token_id) is int, "original answer continuations are not distinct single tokens")
    rendered = []
    for ordinal, row in enumerate(rows):
        for mode in MODES:
            text = prompt(row, mode)
            prefix = tokenize_text(text)
            require(all(tokenize_text(text + choice) == prefix + single
                        for choice, single in zip(ANSWER_TOKENS, target, strict=True)),
                    "answer-boundary tokenization changed")
            rendered.append({"ordinal": ordinal, "mode": mode,
                             "tokens": [tok.bos_token_id] + prefix})
    return rendered, [item[0] for item in target]


def stage_key():
    return digest((HERE / "PROSPECTIVE_E380.md").read_bytes())


def project(args):
    from transformers import AutoTokenizer

    data = source(read(args.input, SOURCE_BYTES, SOURCE_SHA))
    ids = components(data)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, use_fast=True)
    files = {name: digest((args.tokenizer / name).read_bytes()) for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}
    wire, targets = tokenize(data, tok)
    catalog = geometry(lanes(wire))
    args.output.mkdir(mode=0o700)
    blind, owner = args.output / "blind", args.output / "owner"
    blind.mkdir(mode=0o700)
    owner.mkdir(mode=0o700)
    wire_pin = write(blind / "wire.json", wire)
    call = {"study": STUDY, "protocol_sha256": stage_key(), "source_sha256": SOURCE_SHA,
            "tokenizer_files": files, "answer_token_ids": targets, "rows": len(wire),
            "wire_sha256": wire_pin, "geometry": catalog, "answer_key_transferred": False}
    receipt = write(blind / "receipt.json", call)
    group_pin = write(owner / "groups.private.json", ids)
    report = {"study": STUDY, "protocol_sha256": stage_key(), "source_sha256": SOURCE_SHA,
              "source_bytes": SOURCE_BYTES, "questions": QUESTIONS, "components": len(set(ids)),
              "largest_component": max(Counter(ids).values()),
              "reader_receipt_sha256": receipt, "owner_grouping_sha256": group_pin,
              "native_key_retained_or_transferred": False, "raw_rows_exported": False}
    print(write(args.output / "source.safe.json", report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("input", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    project(parser.parse_args())
