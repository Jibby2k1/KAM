"""Owner-local TORQUE dev projection. This stage cannot emit author-primary data."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STUDY = "kam-e399-torque-original-dev-native-event-sets-v1"
PROTOCOL_SHA256 = "a2fbe228d506809ba07cbc50481d70e82a94fcfcca368c68edd5956f8b4e4c3c"
SOURCE_LOCK_SHA256 = "bd1c531d155150545fb8ec6249e8bf81cc9820f315ca456a4ae841258ee60a36"
TECHNICAL_SHA256 = "1e3670b8c87971e8536a4736a5f33f20128acb45345f40d323d4d0e8932d99ca"
RAW_ALTERNATIVES_SHA256 = "bd0cc77fd0b09cd1f8f86dadef932888dce334d1777559f9e6226fbd2e148717"
CODEBOOK_SHA256 = "c0fa020a8f9e7107094ff9d744f755106baa0a0e6ea54dadd9def5b2704d4750"
METRIC = "accepted-span-secondary"
CAP = 32
POSITIONS = 256
PASSAGES = 512
QUESTIONS = 2048
BATCH = 8
WIDTHS = (128, 256, 512, 1024)
VOCABULARY = 128256
FIRST_SPECIAL = 128000
SPAN_PATTERN = re.compile(r"\(([0-9]+),\s*([0-9]+)\)", re.ASCII)
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
ANSWER_PATTERN = re.compile(r"\{(?:[0-9]{3}(?:,[0-9]{3})*)?\}", re.ASCII)
PROMPT_INSTRUCTION = (
    "List the 1-based token numbers of all event tokens that answer the question.\n"
    "Return an increasing set of comma-separated three-digit numbers in braces, "
    "or {} if the answer is empty.\n"
    "Numbered passage tokens:\n"
)


class Stop(ValueError):
    """Failure code is safe to show without a question, span, or identity."""


def require(ok, code):
    if not ok:
        raise Stop(code)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def packed(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate-json-key")
        result[key] = value
    return result


def reject_constant(_value):
    raise Stop("nonfinite-json")


def unpack(data):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=reject_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("invalid-json") from None


def pinned(name, pin):
    data = (HERE / name).read_bytes()
    require(digest(data) == pin, "stage-parent-digest")
    return data


def make_codebook(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def one(text):
        ids = encode(text)
        require(len(ids) == 1 and tokenizer.decode(ids, skip_special_tokens=False) == text,
                "not-a-single-decoder-token")
        return ids[0]

    result = {
        "answer_suffix": encode("Answer:"),
        "bos_token_id": FIRST_SPECIAL,
        "close_token_id": one("}"),
        "comma_token_id": one(","),
        "empty_token_id": one(" {}"),
        "id_token_ids": [one(f"{position:03d}") for position in range(1, POSITIONS + 1)],
        "open_token_id": one(" {"),
    }
    alphabet = [result[name] for name in ("close_token_id", "comma_token_id",
                                         "empty_token_id", "open_token_id")]
    alphabet += result["id_token_ids"]
    require(len(set(alphabet)) == len(alphabet), "aliased-decoder-tokens")
    return result


def load_stage(tokenizer_root):
    pinned("PROSPECTIVE_E399.md", PROTOCOL_SHA256)
    pinned("TECHNICAL_E399.md", TECHNICAL_SHA256)
    pinned("RAW_ALTERNATIVES_E399.md", RAW_ALTERNATIVES_SHA256)
    lock = unpack(pinned("SOURCE_LOCK_E399.json", SOURCE_LOCK_SHA256))
    codebook = unpack(pinned("codebook.json", CODEBOOK_SHA256))
    files = lock["reader"]["tokenizer_files"]
    for name, pin in files.items():
        require(digest((tokenizer_root / name).read_bytes()) == pin, "tokenizer-digest")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_root / "tokenizer.json"))
    require(tokenizer.get_vocab_size() == VOCABULARY, "tokenizer-vocabulary")
    require(make_codebook(tokenizer) == codebook, "tokenizer-codebook")
    return lock, tokenizer, codebook


def read_owner_source(source, authority):
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(source, flags)
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(stream.fileno())
        require(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.getuid()
                and stat.S_IMODE(meta.st_mode) == 0o600, "source-private-local-file")
        limit = authority["bytes"]
        require(meta.st_size == limit, "source-size")
        data = stream.read(limit + 1)
    require(len(data) == limit and git_blob(data) == authority["git_blob_sha1"],
            "source-exact-git-object")
    return data


def text_field(value, code):
    require(type(value) is str and bool(value.strip()), code)
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise Stop(code) from None
    return value


def word_character(char):
    return char == "_" or char.isalnum()


def scan_lattice(text):
    """Independent character scanner to check the regex's position identities."""
    result = []
    i = 0
    while i < len(text):
        start = i
        current = text[i]
        i += 1
        if current.isspace():
            continue
        if word_character(current):
            while i < len(text) and word_character(text[i]):
                i += 1
        result.append((start, i, text[start:i]))
    return result


def lattice(text):
    result = [(match.start(), match.end(), match.group()) for match in TOKEN_PATTERN.finditer(text)]
    require(result == scan_lattice(text), "independent-lattice-mismatch")
    require(1 <= len(result) <= POSITIONS, "passage-position-cap")
    return result


def render(question, positions):
    numbered = "".join(f"{i:03d} {json.dumps(token, ensure_ascii=False)}\n"
                       for i, (_, _, token) in enumerate(positions, 1))
    return (PROMPT_INSTRUCTION + numbered + "Question: "
            + json.dumps(question, ensure_ascii=False) + "\nAnswer:")


def prompt_ids(tokenizer, codebook, question, positions):
    prompt = render(question, positions)
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    require(tokenizer.decode(ids, skip_special_tokens=False) == prompt,
            "prompt-tokenizer-roundtrip")
    require(ids[-len(codebook["answer_suffix"]):] == codebook["answer_suffix"],
            "prompt-answer-suffix")
    require(all(type(token) is int and 0 <= token < FIRST_SPECIAL for token in ids),
            "prompt-special-token")
    require(len(ids) + 1 <= WIDTHS[-1], "reader-width-cap")
    return [codebook["bos_token_id"], *ids]


def source_ranges(answer, text):
    require(type(answer) is dict, "answer-schema")
    indices, spans = answer.get("indices"), answer.get("spans")
    require(type(indices) is list and type(spans) is list and len(indices) == len(spans),
            "answer-lists")
    ranges = []
    for index, span in zip(indices, spans):
        match = SPAN_PATTERN.fullmatch(index) if type(index) is str else None
        require(match is not None and all(len(group) <= 8 for group in match.groups()),
                "answer-offset-format")
        start, end = (int(group) for group in match.groups())
        require(type(span) is str and 0 <= start < end <= len(text)
                and text[start:end] == span and bool(span.strip()),
                "answer-span-disagrees")
        ranges.append((start, end))
    require(len(set(ranges)) == len(ranges), "duplicate-answer-span")
    return sorted(ranges)


def answer_positions(ranges, positions):
    by_offset = {(start, end): i for i, (start, end, _) in enumerate(positions, 1)}
    fast = [by_offset.get(span) for span in ranges]
    slow = [next((i for i, (start, end, _) in enumerate(positions, 1)
                  if (start, end) == span), None) for span in ranges]
    require(fast == slow, "independent-answer-mapping")
    return fast


def article_key(identity):
    article, separator, segment = identity.rpartition("_sentid_")
    require(bool(article) and bool(separator) and re.fullmatch(r"[0-9]+", segment) is not None,
            "author-article-identity")
    return article


def geometry(wire):
    counts = Counter(next(width for width in WIDTHS if len(row["tokens"]) <= width) for row in wire)
    return [{"width": width, "rows": counts[width], "batches": math.ceil(counts[width] / BATCH)}
            for width in WIDTHS]


def verify_wire(wire, codebook):
    require(type(wire) is list and 1 <= len(wire) <= QUESTIONS, "wire-row-count")
    for ordinal, row in enumerate(wire):
        require(type(row) is dict and set(row) == {"ordinal", "tokens", "positions"} and
                type(row["ordinal"]) is int and row["ordinal"] == ordinal, "wire-row-schema")
        positions, ids = row["positions"], row["tokens"]
        require(type(positions) is int and 1 <= positions <= POSITIONS, "wire-positions")
        require(type(ids) is list and 1 < len(ids) <= WIDTHS[-1]
                and ids[0] == codebook["bos_token_id"]
                and all(type(i) is int and 0 <= i < FIRST_SPECIAL for i in ids[1:])
                and ids[-len(codebook["answer_suffix"]):] == codebook["answer_suffix"],
                "wire-token-schema")


def project(raw, tokenizer, codebook):
    root = unpack(raw)
    require(type(root) is dict and 1 <= len(root) <= PASSAGES, "passage-map")
    counts = Counter()
    articles = {}
    passage_ids = set()
    wire, key = [], []
    for passage_object_key, entry in root.items():
        text_field(passage_object_key, "passage-map-identity")
        require(type(entry) is dict and type(entry.get("events")) is dict,
                "author-development-passage-shape")
        passage = text_field(entry.get("passage"), "missing-passage")
        passage_id = text_field(entry["events"].get("passageID"), "missing-passage-identity")
        require(passage_id not in passage_ids, "duplicate-author-passage")
        passage_ids.add(passage_id)
        article = article_key(passage_id)
        component = articles.setdefault(article, len(articles))
        source_questions = entry.get("question_answer_pairs")
        require(type(source_questions) is dict and len(source_questions) > 0,
                "author-development-question-map")
        positions = lattice(passage)
        counts["max_passage_positions"] = max(counts["max_passage_positions"], len(positions))
        for question, result in source_questions.items():
            require(len(wire) < QUESTIONS, "question-cap")
            ordinal = len(wire)
            question = text_field(question, "missing-question")
            require(type(result) is dict, "question-result-schema")
            accepted = source_ranges(result.get("answer"), passage)
            mapped = answer_positions(accepted, positions)
            counts["max_accepted_positions"] = max(counts["max_accepted_positions"], len(accepted))
            counts["over_32_accepted_questions"] += len(accepted) > CAP
            misses = mapped.count(None)
            counts["unrepresented_accepted_spans"] += misses
            counts["unrepresented_accepted_questions"] += misses > 0
            counts["empty_accepted_questions"] += not accepted
            individual = result.get("individual_answers")
            require(type(individual) is list and bool(individual), "raw-alternatives-schema")
            records = []
            for annotation in individual:
                ranges = source_ranges(annotation, passage)
                alternative = answer_positions(ranges, positions)
                counts["raw_alternatives"] += 1
                counts["max_raw_alternative_positions"] = max(
                    counts["max_raw_alternative_positions"], len(ranges))
                counts["over_32_raw_alternatives"] += len(ranges) > CAP
                counts["unrepresented_raw_alternative_spans"] += alternative.count(None)
                counts["unrepresented_raw_alternatives"] += None in alternative
                records.append({"char_ranges": [list(span) for span in ranges],
                                "position_ids": alternative})
            role = result.get("is_default_question")
            if type(role) is not bool:
                role = None
            counts["explicit_warmup_flags"] += role is not None
            wire.append({"ordinal": ordinal, "tokens": prompt_ids(tokenizer, codebook, question,
                                                                    positions),
                         "positions": len(positions)})
            key.append({"ordinal": ordinal, "component": component, "article_id": article,
                        "passage_id": passage_id, "author_question": question,
                        "accepted_char_ranges": [list(span) for span in accepted],
                        "is_default_question": role, "accepted_position_ids": mapped,
                        "raw_alternatives": records})
    verify_wire(wire, codebook)
    counts.update({"rows": len(wire), "passages": len(passage_ids), "article_components": len(articles)})
    return wire, key, dict(counts)


def canonical_prediction(text, positions):
    require(type(positions) is int and 1 <= positions <= POSITIONS, "prediction-universe")
    require(type(text) is str and ANSWER_PATTERN.fullmatch(text) is not None, "prediction-grammar")
    selected = tuple(int(part) for part in text[1:-1].split(",")) if text != "{}" else ()
    require(len(selected) <= CAP and all(1 <= position <= positions for position in selected),
            "prediction-range")
    require(all(left < right for left, right in zip(selected, selected[1:])), "prediction-order")
    return selected


def encoded_answer(codebook, selected):
    if not selected:
        return [codebook["empty_token_id"]]
    ids = [codebook["open_token_id"]]
    for position in selected:
        if len(ids) > 1:
            ids.append(codebook["comma_token_id"])
        ids.append(codebook["id_token_ids"][position - 1])
    ids.append(codebook["close_token_id"])
    return ids


def accepted_span_score(prediction, gold):
    if not prediction and not gold:
        return (1.0, True)
    prediction, gold = set(prediction), set(gold)
    return (2 * len(prediction & gold) / (len(prediction) + len(gold)), prediction == gold)


def secondary_qualified(counts):
    return not any(counts[name] for name in (
        "unrepresented_accepted_questions", "over_32_accepted_questions",
        "unrepresented_raw_alternatives", "over_32_raw_alternatives"))


def write_exclusive(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def owner_transaction(destination, safe, receipt=None, wire_bytes=None, key=None):
    require(not destination.exists() and not destination.is_symlink(), "destination-exists")
    scratch = Path(tempfile.mkdtemp(prefix=".e399-", dir=destination.parent))
    try:
        write_exclusive(scratch / "source.safe.json", packed(safe))
        if receipt is not None:
            reader = scratch / "reader"
            reader.mkdir(mode=0o700)
            write_exclusive(reader / "receipt.json", packed(receipt))
            write_exclusive(reader / "wire.json", wire_bytes)
            write_exclusive(scratch / "owner-key.json", packed(key))
        require(not destination.exists() and not destination.is_symlink(), "destination-exists")
        scratch.rename(destination)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def owner_project(source, tokenizer_root, destination, release_secondary):
    lock, tokenizer, codebook = load_stage(tokenizer_root)
    authority = lock["authority"]["dev"]
    raw = read_owner_source(source, authority)
    implementation_sha = digest(Path(__file__).read_bytes())
    source_sha = digest(raw)
    common = {
        "study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "technical_sha256": TECHNICAL_SHA256,
        "source_lock_sha256": SOURCE_LOCK_SHA256, "source_sha256": source_sha,
        "source_git_blob_sha1": authority["git_blob_sha1"], "metric_track": METRIC,
        "answer_key_transferred": False,
    }
    try:
        wire, key, counts = project(raw, tokenizer, codebook)
    except Stop as error:
        safe = {**common, "source_bytes": len(raw), "projector_sha256": implementation_sha,
                "secondary_source_qualified": False, "author_primary_qualified": False,
                "reader_released": False, "raw_alternatives_sha256": RAW_ALTERNATIVES_SHA256,
                "stop": str(error)}
        owner_transaction(destination, safe)
        return safe

    wire_geometry = geometry(wire)
    qualified = secondary_qualified(counts)
    released = qualified and release_secondary
    safe = {**common, "source_bytes": len(raw), "projector_sha256": implementation_sha,
            "secondary_source_qualified": qualified, "author_primary_qualified": False,
            "reader_released": released, "census": counts, "geometry": wire_geometry,
            "raw_alternatives_sha256": RAW_ALTERNATIVES_SHA256}
    if released:
        wire_data = packed(wire)
        private_key = {"rows": key, "source_sha256": source_sha, "wire_sha256": digest(wire_data),
                       "metric_track": METRIC}
        receipt = {**common, "tokenizer_files": lock["reader"]["tokenizer_files"],
                   "codebook_sha256": CODEBOOK_SHA256, "rows": len(wire),
                   "wire_sha256": digest(wire_data), "geometry": wire_geometry}
        safe.update({"owner_key_sha256": digest(packed(private_key)),
                     "reader_receipt_sha256": digest(packed(receipt)),
                     "wire_sha256": digest(wire_data), "codebook_sha256": CODEBOOK_SHA256})
        owner_transaction(destination, safe, receipt, wire_data, private_key)
    else:
        owner_transaction(destination, safe)
    return safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-qualified-secondary", action="store_true",
                        help="Explicit separate decision to release a qualifying secondary only")
    args = parser.parse_args()
    try:
        safe = owner_project(args.source, args.tokenizer, args.output, args.release_qualified_secondary)
    except Stop as error:
        raise SystemExit(str(error)) from None
    except OSError:
        raise SystemExit("owner-local-file-error") from None
    print(json.dumps({"author_primary_qualified": False, "safe_sha256": digest(packed(safe)),
                      "secondary_source_qualified": safe["secondary_source_qualified"],
                      "reader_released": safe["reader_released"]}, sort_keys=True))


if __name__ == "__main__":
    main()
