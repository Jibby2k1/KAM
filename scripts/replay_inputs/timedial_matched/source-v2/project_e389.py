"""Owner-local, individually frozen TimeDial source and numeric reader projection."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import hmac
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

HERE = Path(__file__).resolve().parent
STUDY = "kam-e389-timedial-native-challenge-v1"
LOCK_PIN = "d76dd714287f13812f97dbf9b944cb7131d12765b943b40985c308569eb0c47b"
PROTOCOL_PIN = "42fba28280b9abbf1291646ee408eea0d0973b2a93d8f8e2142c2a1fbaee216f"
AUTH = "authorized-owner-E389-TimeDial-noncommercial-blind-projection"
QUESTIONS, EXTRAS = 1104, 342
BATCH, WIDTHS = 8, (64, 128, 256, 512, 1024, 2048)
MODES = ("full-native", "full-mirror", "hide-native", "hide-mirror")
LETTERS, ANSWER_IDS, BOS = "ABCD", (362, 426, 356, 423), 128000
SOURCE_BYTES = 1_613_806
SOURCE_GIT_BLOB = "2684bce1aa5e53da1cc1879079e2b5c946ac7d04"
MASK = "<MASK>"
FIELDS = {"id", "conversation", "correct1", "correct2", "incorrect1", "incorrect1_rule", "incorrect2", "incorrect2_rule"}
CANDIDATES = ("correct1", "correct2", "incorrect1", "incorrect2")


class Stop(ValueError):
    """A safe source study stop code."""


def require(test, reason):
    if not test:
        raise Stop(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def pairs(items):
    out = {}
    for key, value in items:
        require(key not in out, "duplicate-json-key")
        out[key] = value
    return out


def bad_number(_):
    raise Stop("non-json-number")


def load_json(data):
    try:
        return json.loads(data.decode("utf-8", "strict"), object_pairs_hook=pairs, parse_constant=bad_number)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("source-json") from None


def check_stage():
    raw = (HERE / "SOURCE_LOCK_E389.json").read_bytes()
    require(digest(raw) == LOCK_PIN and digest((HERE / "PROSPECTIVE_E389.md").read_bytes()) == PROTOCOL_PIN,
            "source-stage-pin")
    return load_json(raw)


def git_blob(data):
    prefix = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(prefix + data).hexdigest()


def original_bytes(path):
    require(path.is_absolute() and path.parent.resolve() == path.parent, "raw-source-path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077 and
                info.st_uid == os.geteuid() and info.st_size == SOURCE_BYTES, "raw-source-custody")
        data = handle.read(SOURCE_BYTES + 1)
    require(len(data) == SOURCE_BYTES and git_blob(data) == SOURCE_GIT_BLOB, "raw-source-authentication")
    return data


def text(value, cap, *, allow_blank=False):
    require(type(value) is str and (allow_blank or bool(value.strip())), "empty-or-nonstring-field")
    try:
        n = len(value.encode("utf-8", "strict"))
    except UnicodeError:
        raise Stop("malformed-unicode-field") from None
    require(n <= cap and all((ord(c) >= 32 and ord(c) != 127) or c in "\r\n\t" for c in value),
            "text-field-boundary")
    return value


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def distractor_rule(value):
    match = re.fullmatch(r"rule +([123])", normalize(text(value, 128)))
    return int(match[1]) if match else 0


@dataclass(frozen=True)
class Record:
    uid: int
    turns: tuple
    masked_turn: int
    choices: tuple
    native_rules: tuple

    def grouping(self):
        repaired = list(self.turns)
        repaired[self.masked_turn] = repaired[self.masked_turn].replace(MASK, self.choices[0], 1)
        strict = tuple(map(normalize, repaired))
        masked = tuple(map(normalize, self.turns))
        response = (normalize(self.turns[self.masked_turn]), tuple(sorted(map(normalize, self.choices))))
        return strict, masked, response


def parse(data, expected_main=QUESTIONS, expected_extra=EXTRAS):
    doc = load_json(data)
    if type(doc) is dict:
        require(all(type(row) is dict and type(row.get("id")) is int and str(row["id"]) == key
                    for key, row in doc.items()), "object-index-binding")
        form, docs = "integer-id-object", list(doc.values())
    else:
        require(type(doc) is list, "author-top-level-shape")
        form, docs = "array", doc
    require(len(docs) == expected_main + expected_extra, "full-author-denominator")
    seen, main, extras = set(), [], 0
    for row in docs:
        require(type(row) is dict and set(row) == FIELDS, "author-record-fields")
        uid, turns = row["id"], row["conversation"]
        require(type(uid) is int and 0 <= uid < 10**9 and uid not in seen, "author-id")
        seen.add(uid)
        require(type(turns) is list and 0 < len(turns) <= 256, "author-turn-array")
        turns = tuple(text(turn, 16_384, allow_blank=True) for turn in turns)
        matching = [i for i, turn in enumerate(turns) for _ in range(turn.count(MASK))]
        require(len(matching) == 1, "carrier-mask")
        choices = tuple(text(row[field], 4096) for field in CANDIDATES)
        rules = (None, None, distractor_rule(row["incorrect1_rule"]), distractor_rule(row["incorrect2_rule"]))
        if normalize(choices[1]) == "none":
            extras += 1
        else:
            main.append(Record(uid, turns, matching[0], choices, rules))
    require(len(main) == expected_main and extras == expected_extra, "paper-extra-partition")
    return main, form


def keyed(seed, label, value):
    return hmac.new(seed, encode([STUDY, label, value]), hashlib.sha256).hexdigest()


def group_ids(records, seed):
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    initial, witnesses = defaultdict(list), {}
    keys = [record.grouping() for record in records]
    for i, (strict, masked, response) in enumerate(keys):
        initial[strict].append(records[i].uid)
        for name, value in (("restored", strict), ("masked", masked), ("same-task", response)):
            first = witnesses.setdefault((name, value), i)
            a, b = find(i), find(first)
            if a != b:
                parents[max(a,b)] = min(a,b)
    pooled = defaultdict(list)
    for i, row in enumerate(records):
        pooled[find(i)].append(row.uid)
    return {row.uid: (keyed(seed, "bounded-source-component", sorted(pooled[find(i)])),
                      keyed(seed, "restored-dialogue-component", sorted(initial[keys[i][0]])))
            for i, row in enumerate(records)}


def layouts(records, nonce):
    require(type(nonce) is bytes and len(nonce) == 32, "owner-nonce")
    groups = group_ids(records, nonce)
    ordered = sorted(records, key=lambda row: (keyed(nonce, "item-order", row.uid), row.uid))
    for ordinal, row in enumerate(ordered):
        order = sorted(range(4), key=lambda slot: (keyed(nonce, "label-blind-option-order", [row.uid, slot]), slot))
        choices = tuple(row.choices[slot] for slot in order)
        gold = sorted(i for i, slot in enumerate(order) if slot in (0, 1))
        component, original = groups[row.uid]
        yield ordinal, row, choices, {
            "ordinal": ordinal, "component": component, "original_component": original,
            "gold": gold, "negative_rules": [row.native_rules[slot] for slot in order],
            "duplicate_literals": len(set(map(normalize, choices))) < 4,
        }


def prompt(row, choices, mode):
    require(mode in MODES and len(choices) == 4, "source-mode")
    material = row.turns if mode.startswith("full-") else (row.turns[row.masked_turn],)
    order = choices[2:] + choices[:2] if mode.endswith("-mirror") else choices
    quote = lambda value: json.dumps(value, ensure_ascii=False)
    lines = [
        "Choose the most plausible completion of <MASK> in the dialogue. Answer with one option letter.",
        "Dialogue:", *(quote(turn) for turn in material), "Options:",
        *(f"{letter}. {quote(choice)}" for letter, choice in zip(LETTERS, order, strict=True)),
        "Answer:",
    ]
    return "\n".join(lines)


def token_prefix(tok, text_value):
    encoded = tok.encode(text_value, add_special_tokens=False).ids
    require(type(encoded) is list and 0 < len(encoded) < max(WIDTHS) and
            all(type(i) is int and 0 <= i < BOS for i in encoded), "reader-token-overflow-or-special")
    require(tok.decode(encoded, skip_special_tokens=False) == text_value, "reader-tokenizer-roundtrip")
    for letter, answer_id in zip(LETTERS, ANSWER_IDS, strict=True):
        expanded = tok.encode(text_value + " " + letter, add_special_tokens=False).ids
        require(expanded == encoded + [answer_id], "reader-answer-boundary")
    return [BOS] + encoded


def geometry(wire, questions=QUESTIONS):
    require(type(wire) is list and len(wire) == len(MODES)*questions, "wire-denominator")
    cells = defaultdict(int)
    for i, row in enumerate(wire):
        expected_ordinal, mode_index = divmod(i, len(MODES))
        mode = MODES[mode_index]
        require(type(row) is dict and set(row) == {"ordinal", "mode", "tokens"} and
                type(row["ordinal"]) is int and row["ordinal"] == expected_ordinal and row["mode"] == mode,
                "wire-coordinate")
        tokens = row["tokens"]
        require(type(tokens) is list and 1 < len(tokens) <= max(WIDTHS) and tokens[0] == BOS and
                all(type(idx) is int and 0 <= idx < BOS for idx in tokens[1:]), "wire-tokens")
        bucket = next(width for width in WIDTHS if width >= len(tokens))
        cells[mode, bucket] += 1
    return [{"mode": mode, "width": width, "rows": cells[mode, width],
             "batches": (cells[mode, width] + BATCH - 1)//BATCH}
            for mode in MODES for width in WIDTHS if cells[mode, width]]


def build(records, nonce, tok):
    wire, rows = [], []
    for ordinal, row, choices, key in layouts(records, nonce):
        for mode in MODES:
            wire.append({"ordinal": ordinal, "mode": mode, "tokens": token_prefix(tok, prompt(row, choices, mode))})
        rows.append(key)
    return wire, rows


def load_tokenizer(path, lock):
    expected = lock["tokenizer"]["files"]
    actual = {name: digest((path / name).read_bytes()) for name in expected}
    require(actual == expected and version("tokenizers") == lock["tokenizer"]["version"], "tokenizer-pin")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    require(tokenizer.get_vocab_size() == lock["runner"]["vocab"]
            and tokenizer.token_to_id("<|begin_of_text|>") == BOS, "tokenizer-vocab")
    require(token_prefix(tokenizer, "Answer:") == [BOS, 16533, 25], "answer-fixture")
    return tokenizer, actual


def write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(data)


def artifact_bundle(source_sha, form, wire, key_rows, nonce, files, *, questions=QUESTIONS, extras=EXTRAS):
    wire_data = encode(wire)
    source = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "source_lock_sha256": LOCK_PIN,
              "source_sha256": source_sha, "source_git_blob_sha1": SOURCE_GIT_BLOB, "source_bytes": SOURCE_BYTES,
              "source_records": questions+extras, "native_questions": questions, "excluded_single_positive_extras": extras,
              "source_top_level": form, "source_role": "official-test-challenge", "native_rows_exported": False}
    source_data = encode(source)
    receipt = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "source_lock_sha256": LOCK_PIN,
               "source_sha256": source_sha, "source_git_blob_sha1": SOURCE_GIT_BLOB,
               "tokenizer_files": files, "answer_token_ids": list(ANSWER_IDS), "rows": len(wire),
               "wire_sha256": digest(wire_data), "geometry": geometry(wire, questions),
               "answer_key_transferred": False}
    receipt_data = encode(receipt)
    binding = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "source_lock_sha256": LOCK_PIN,
               "source_receipt_sha256": digest(source_data), "reader_receipt_sha256": digest(receipt_data),
               "blind_wire_sha256": digest(wire_data)}
    key_data = encode({**binding, "rows": key_rows})
    custody = {**binding, "grade_key_sha256": digest(key_data), "nonce_hex": nonce.hex(),
               "native_questions": questions}
    return source_data, wire_data, receipt_data, key_data, encode(custody)


def project(args):
    require(args.authorization == AUTH, "owner-authorization")
    lock = check_stage()
    root = args.output
    require(root.is_absolute() and root.parent.is_dir() and root.parent.resolve() == root.parent
            and not root.exists() and not root.is_symlink(), "fresh-owner-output")
    raw = original_bytes(args.input)
    records, form = parse(raw)
    nonce = os.urandom(32)
    tokenizer, files = load_tokenizer(args.tokenizer, lock)
    wire, key = build(records, nonce, tokenizer)
    source_data, wire_data, reader_data, key_data, custody_data = artifact_bundle(
        digest(raw), form, wire, key, nonce, files)
    root.mkdir(mode=0o700)
    reader, owner = root/"reader-stage", root/"owner-private"
    reader.mkdir(mode=0o700)
    owner.mkdir(mode=0o700)
    write(root/"source.safe.json", source_data)
    write(reader/"blind-wire.json", wire_data)
    write(reader/"reader-receipt.json", reader_data)
    write(owner/"grade-key.private.json", key_data)
    return write(owner/"custody.private.json", custody_data)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("input", "tokenizer", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--authorization", required=True)
    try:
        os.umask(0o077)
        print(project(cli.parse_args()))
    except Stop as failure:
        raise SystemExit(f"E389 projection stopped ({failure})") from None
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise SystemExit("E389 projection stopped at a local artifact or tokenizer gate") from None
