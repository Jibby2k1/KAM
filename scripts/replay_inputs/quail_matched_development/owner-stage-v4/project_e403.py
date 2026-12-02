"""Owner-local projection of the separately released QuAIL blind dev questions."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

HERE = Path(__file__).resolve().parent
STUDY = "kam-e403-quail-native-development-v1"
PROTOCOL_SHA = "878627eab56069943b15d3aebbdbfcbed7b68a93818d46537ca6a01cc4f3bec7"
LOCK_SHA = "1d60247c28ee00765bd5fdc2adbfe6a229ae34891f8f12bfe1e41ed8897e1a1c"
TECHNICAL_V2_SHA = "7d19e98d9b0d56bb8eb2e8c06c0f6fcfb7d3c45c75bd568c38fb8788ee25a9d8"
TECHNICAL_SHA = "d43b99787ecde9b0ef8376ec57a4d5295bd6960e164b16d85e2437fcbb5c7f7e"
ROWS, CONTEXTS, COMPONENTS, BATCH = 2164, 120, 119, 8
MODES = ("full-native", "full-mirror", "hide-native", "hide-mirror")
WIDTHS = (64, 128, 256, 512, 1024, 2048)
MIRROR = (2, 3, 0, 1)
LETTERS, ANSWER_IDS, BOS = "ABCD", (362, 426, 356, 423), 128000
CORE = {"id", "context", "question", "answers"}
OPTIONAL = {"context_id", "question_id", "metadata", "domain", "question_type"}
RICH_REQUIRED = {"domain", "question_type", "correct_answer_id"}
STEM = "Use the passage when present. Choose the best answer and give one option letter."
ID_PART = re.compile(r"[A-Za-z0-9_-]{1,96}\Z")


class Stop(ValueError):
    """Private source rejection with a fixed safe category."""


def require(ok, code):
    if not ok:
        raise Stop(code)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("ascii")


def no_duplicate(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def no_constant(_symbol):
    raise Stop("nonfinite-json")


def decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicate,
                          parse_constant=no_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("malformed-json") from None


def stage():
    protocol = (HERE / "PROSPECTIVE_E403.md").read_bytes()
    lock_bytes = (HERE / "SOURCE_LOCK_E403.json").read_bytes()
    technical_v2 = (HERE / "TECHNICAL_E403_V2.md").read_bytes()
    technical = (HERE / "TECHNICAL_E403_V3.md").read_bytes()
    require(digest(protocol) == PROTOCOL_SHA and digest(lock_bytes) == LOCK_SHA
            and digest(technical_v2) == TECHNICAL_V2_SHA
            and digest(technical) == TECHNICAL_SHA, "source-stage-pin")
    return decode(lock_bytes)


def private_bytes(path, *, limit, sha=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077 and 0 < info.st_size <= limit, "owner-file-custody")
        raw = stream.read(info.st_size + 1)
    require(len(raw) == info.st_size and (sha is None or digest(raw) == sha),
            "owner-file-binding")
    return raw


def author_bytes(path, obj):
    raw = private_bytes(path, limit=obj["bytes"])
    require(len(raw) == obj["bytes"] and blob(raw) == obj["git_blob_sha1"], "author-object-binding")
    return raw


def content(value, cap):
    require(type(value) is str and bool(value.strip()), "source-text-type")
    try:
        n = len(value.encode("utf-8"))
    except UnicodeError:
        raise Stop("source-unicode") from None
    require(n <= cap and all((ord(c) >= 32 and ord(c) != 127) or c in "\n\t\r" for c in value),
            "source-text-bounds")
    return value


def valid_part(value):
    return type(value) is str and ID_PART.fullmatch(value) is not None


@dataclass(frozen=True)
class Item:
    qid: str
    context_id: str
    context: str
    question: str
    answers: tuple
    domain: str | None
    question_type: str | None
    gold: int | None

    def input_commit(self):
        return digest(encode([self.qid, self.context_id, self.context, self.question, self.answers]))


def parse(raw, *, rich, questions=ROWS, contexts=CONTEXTS, components=COMPONENTS):
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    require(len(lines) == questions and all(0 < len(line) <= 24_000 for line in lines),
            "official-row-denominator-or-line-bound")
    seen_ids, context_text = set(), {}
    result = []
    for line in lines:
        item = decode(line)
        required = CORE | (RICH_REQUIRED if rich else set())
        permitted = CORE | OPTIONAL | ({"correct_answer_id"} if rich else set())
        require(type(item) is dict and required <= item.keys() <= permitted, "author-record-fields")
        qid = item["id"]
        require(valid_part(qid) and qid not in seen_ids, "author-question-id")
        seen_ids.add(qid)
        context_prefix, sep, question_suffix = qid.rpartition("_")
        require(sep == "_" and valid_part(context_prefix) and valid_part(question_suffix),
                "author-id-components")
        if "context_id" in item:
            content(item["context_id"], 128)
        context_id = context_prefix
        question_id = item.get("question_id", question_suffix)
        if type(question_id) is int and 0 <= question_id <= 999999:
            question_id = str(question_id)
        require(valid_part(context_id) and valid_part(question_id)
                and qid == f"{context_id}_{question_id}", "author-id-alignment")
        context = content(item["context"], 16_384)
        question = content(item["question"], 4096)
        values = item["answers"]
        require(type(values) is list and len(values) == 4, "author-answer-positions")
        answers = tuple(content(value, 4096) for value in values)
        require(context_text.setdefault(context_id, context) == context, "author-context-component")
        domain, kind = item.get("domain"), item.get("question_type")
        if domain is not None:
            domain = content(domain, 64)
        if kind is not None:
            kind = content(kind, 64)
        if rich:
            require(domain is not None and kind is not None, "author-rich-metadata")
        if "metadata" in item:
            metadata = item["metadata"]
            require(type(metadata) is dict and set(metadata) <= {"author", "title", "url"},
                    "author-metadata-structure")
            require(all(value is None or type(value) is str for value in metadata.values()),
                    "author-metadata-values")
        gold = item.get("correct_answer_id")
        if rich:
            require(type(gold) is int and 0 <= gold < 4, "author-rich-gold-identity")
        result.append(Item(qid, context_id, context, question, answers, domain, kind, gold))
    require(len(context_text) == contexts and len(set(context_text.values())) == components,
            "author-context-denominator")
    return result


def prompt(item, mode):
    require(mode in MODES, "invalid-mode")
    layout = MIRROR if mode.endswith("-mirror") else range(4)
    quoted = lambda value: json.dumps(value, ensure_ascii=False)
    parts = [STEM, "Passage:"]
    if mode.startswith("full-"):
        parts.append(quoted(item.context))
    parts.extend(["Question:", quoted(item.question), "Options:"])
    parts.extend(f"{letter}. {quoted(item.answers[i])}"
                 for letter, i in zip(LETTERS, layout, strict=True))
    parts.append("Answer:")
    return "\n".join(parts)


def prefix(tokenizer, prompt_text):
    ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
    require(1 < len(ids) < WIDTHS[-1] and all(type(i) is int and 0 <= i < BOS for i in ids),
            "reader-width-or-special-id")
    require(ids[-2:] == [16533, 25]
            and tokenizer.decode(ids, skip_special_tokens=False) == prompt_text, "reader-suffix-or-roundtrip")
    for letter, token in zip(LETTERS, ANSWER_IDS, strict=True):
        expected = tokenizer.encode(prompt_text + " " + letter, add_special_tokens=False).ids
        require(expected == [*ids, token], "reader-exact-letter-extension")
    return [BOS, *ids]


def tokenizer_for(root, lock):
    files = lock["reader"]["tokenizer_files"]
    actual = {name: digest((root / name).read_bytes()) for name in files}
    require(files == actual, "tokenizer-pin")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    require(tokenizer.get_vocab_size() == 128256
            and tokenizer.token_to_id("<|begin_of_text|>") == BOS
            and prefix(tokenizer, "Answer:") == [BOS, 16533, 25], "tokenizer-vocab-and-abi")
    return tokenizer


def geometry(wire, count):
    require(len(wire) == count * len(MODES), "complete-wire-denominator")
    counts = Counter()
    for index, row in enumerate(wire):
        ordinal, mode_index = divmod(index, len(MODES))
        mode = MODES[mode_index]
        require(type(row) is dict and set(row) == {"ordinal", "mode", "tokens"}
                and type(row["ordinal"]) is int and row["ordinal"] == ordinal and row["mode"] == mode,
                "complete-wire-identity")
        ids = row["tokens"]
        require(type(ids) is list and 3 <= len(ids) <= WIDTHS[-1]
                and ids[0] == BOS and ids[-2:] == [16533, 25]
                and all(type(t) is int and 0 <= t < BOS for t in ids[1:]), "wire-token-identity")
        bucket = next(width for width in WIDTHS if width >= len(ids))
        counts[(mode, bucket)] += 1
    return [{"mode": mode, "width": width, "rows": n, "batches": (n + BATCH - 1) // BATCH}
            for mode in MODES for width in WIDTHS if (n := counts[(mode, width)])]


def build(items, tokenizer):
    require(all(item.gold is None for item in items), "nonblind-items")
    groups, author_groups, wire, index = {}, {}, [], []
    for ordinal, item in enumerate(items):
        component = groups.setdefault(item.context, len(groups))
        author_component = author_groups.setdefault(item.context_id, len(author_groups))
        index.append({"ordinal": ordinal, "author_id": item.qid, "component": component,
                      "author_component": author_component,
                      "context_sha256": digest(item.context.encode("utf-8")),
                      "context_id": item.context_id, "input_sha256": item.input_commit(),
                      "question_type": item.question_type, "domain": item.domain})
        for mode in MODES:
            wire.append({"ordinal": ordinal, "mode": mode, "tokens": prefix(tokenizer, prompt(item, mode))})
    geometry(wire, len(items))
    return wire, index


def outputs(raw_sha, blob_pin, byte_count, items, wire, index, tokenizer_files):
    wire_raw = encode(wire)
    wire_geometry = geometry(wire, len(items))
    reader = {"study": STUDY, "protocol_sha256": PROTOCOL_SHA, "source_lock_sha256": LOCK_SHA,
              "source_sha256": raw_sha, "source_git_blob_sha1": blob_pin, "tokenizer_files": tokenizer_files,
              "answer_token_ids": list(ANSWER_IDS), "rows": len(wire),
              "wire_sha256": digest(wire_raw), "geometry": wire_geometry,
              "answer_key_transferred": False}
    reader_raw = encode(reader)
    owner_index = {key: reader[key] for key in ("study", "protocol_sha256", "source_lock_sha256", "source_sha256",
                                               "source_git_blob_sha1", "wire_sha256")}
    owner_index.update({"reader_receipt_sha256": digest(reader_raw), "rows": index})
    index_raw = encode(owner_index)
    kind_counts = Counter(item.question_type for item in items)
    safe = {"study": STUDY, "protocol_sha256": PROTOCOL_SHA, "source_lock_sha256": LOCK_SHA,
            "source_technical_sha256": TECHNICAL_SHA,
            "source_sha256": raw_sha, "source_git_blob_sha1": blob_pin, "source_bytes": byte_count,
            "source_role": "official-quail-v1.3-leaderboard-dev-questions",
            "native_questions": len(items), "author_contexts": len(set(x.context_id for x in items)),
            "context_components": len(set(x.context for x in items)),
            "duplicate_option_string_questions": sum(len(set(i.answers)) < 4 for i in items),
            "blind_author_types_available": kind_counts[None] == 0,
            "blind_temporal_counts": ({kind: kind_counts[kind] for kind in ("Temporal_order", "Event_duration")}
                                      if kind_counts[None] == 0 else None),
            "reader_receipt_sha256": digest(reader_raw), "blind_wire_sha256": digest(wire_raw),
            "owner_index_sha256": digest(index_raw), "author_key_opened": False,
            "rich_dev_opened": False, "projector_sha256": digest(Path(__file__).read_bytes())}
    return [(Path("source.safe.json"), encode(safe)),
            (Path("reader-stage") / "blind-wire.json", wire_raw),
            (Path("reader-stage") / "reader-receipt.json", reader_raw),
            (Path("owner-private") / "dev-index.private.json", index_raw)]


def store_outputs(destination, files):
    require(destination.parent.is_dir() and not destination.exists()
            and not destination.is_symlink(), "owner-output-must-be-fresh")
    work = Path(tempfile.mkdtemp(prefix=".e403-", dir=destination.parent))
    try:
        for rel, data in files:
            loc = work / rel
            loc.parent.mkdir(exist_ok=True, mode=0o700)
            fd = os.open(loc, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
        require(not destination.exists() and not destination.is_symlink(), "owner-output-must-be-fresh")
        work.rename(destination)
    finally:
        if work.exists():
            shutil.rmtree(work)


def project(args):
    lock = stage()
    obj = lock["objects"]["author_blind"]
    raw = author_bytes(args.input, obj)
    items = parse(raw, rich=False)
    tokenizer = tokenizer_for(args.tokenizer, lock)
    wire, index = build(items, tokenizer)
    files = outputs(digest(raw), obj["git_blob_sha1"], len(raw), items, wire, index,
                    lock["reader"]["tokenizer_files"])
    store_outputs(args.output, files)
    return digest(files[0][1])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "tokenizer", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    try:
        print(project(cli.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, RuntimeError):
        raise SystemExit("local-owner-artifact-or-tokenizer-failed") from None


if __name__ == "__main__":
    main()
