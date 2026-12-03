"""Join pinned publisher members to earlier project exposure records on HPG."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata

from qualify_musique import content_id, identities, pin

TRAIN = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
DEV = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
QID = re.compile(r"[234]hop__\d+(?:_\d+)+")
PIN = re.compile(r"[a-f0-9]{64}")
LEGACY_PINS = {"foil_id", "support_ids", "premise_source_ids", "filler_ids",
               "evidence_title_sha256", "premise_title_sha256", "support_title_sha256",
               "foil_title_sha256", "document_key_hashes"}


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().replace("_", " ").split())


def old_words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def digest_word(text):
    return sha256(text.encode()).hexdigest()


def paragraph_keys(row):
    title = title_key(row["title"])
    body = old_words(row["paragraph_text"])
    return title, digest_word(title), digest_word(body), digest_word(title + "\x1f" + body)


def nested_records(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from nested_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_records(child)


def inventory(paths):
    ids, words, keys, files = set(), set(), set(), set()
    for path in paths:
        source_pin = pin(path)
        if source_pin in files:
            continue
        files.add(source_pin)
        payload = path.read_bytes()
        try:
            text = (gzip.decompress(payload) if payload[:2] == bytes((31, 139)) else payload).decode("utf-8-sig")
            records = json.loads(text)
        except (OSError, UnicodeError, ValueError) as error:
            raise ValueError(f"Unreadable reservation source {path.name}") from error
        ids.update(QID.findall(text))
        for key, value in nested_records(records):
            if key in LEGACY_PINS:
                keys.update(item for item in (value if isinstance(value, list) else [value])
                            if isinstance(item, str) and PIN.fullmatch(item))
            elif key == "question" and isinstance(value, str):
                words.add(content_id(value))
            elif key == "title" and isinstance(value, str):
                keys.add(title_key(value))
    if not ids or not keys:
        raise ValueError("previous role inventory lacks IDs or document commitments")
    return ids, words, keys, sorted(files)


def publisher(path, expected):
    opener = gzip.open if path.suffix == ".gz" else open
    h = sha256()
    result = []
    with opener(path, "rb") as source:
        for line in source:
            h.update(line)
            if line.strip():
                result.append(json.loads(line))
    if h.hexdigest() != expected:
        raise ValueError("publisher member commitment mismatch")
    return result


def reserve(rows, ids, words, keys):
    blocked = {("id", v) for v in ids} | {("question", v) for v in words}
    for row in rows:
        if row["id"] in ids or content_id(row["question"]) in words:
            blocked.update(identities(row))
            for paragraph in row["paragraphs"]:
                keys.update(paragraph_keys(paragraph))
    return blocked


def qualify(rows, blocked, key_bank, earlier_supports, count, role):
    accepted, counters = [], Counter()
    for row in sorted(rows, key=lambda record: digest_word(role + ":" + record["id"])):
        supporting = [p for p in row["paragraphs"] if p["is_supporting"]]
        native_foils = len(row["paragraphs"]) - len(supporting)
        question = set(old_words(row["question"]).split())
        topic_foils = [p for p in row["paragraphs"] if not p["is_supporting"] and
                      len(question.intersection(old_words(p["paragraph_text"]).split())) >= 2]
        if not row["answerable"] or len(supporting) != 2 or not row["answer"] or native_foils < 4 or not topic_foils:
            counters["outside_role"] += 1
            continue
        prior = identities(row) & blocked
        if prior:
            counters.update("reserved_" + key for key in {key for key, _ in prior})
            continue
        surface = {part for p in supporting for part in paragraph_keys(p)}
        all_documents = {part for p in row["paragraphs"] for part in paragraph_keys(p)}
        if surface & key_bank:
            counters["reserved_support_document"] += 1
            continue
        if all_documents & earlier_supports:
            counters["contains_prior_role_support"] += 1
            continue
        accepted.append(row)
        blocked.update(identities(row))
        key_bank.update(all_documents)
        earlier_supports.update(surface)
        if len(accepted) == count:
            break
    counters["qualified"] = len(accepted)
    return accepted, dict(counters)


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("train", "dev", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--reserve", action="append", required=True, type=Path)
    cli.add_argument("--held-publisher", choices=("dev", "train"), default="dev")
    for key, n in (("fit_n", 64), ("develop_n", 32), ("held_n", 96)):
        cli.add_argument("--" + key.replace("_", "-"), type=int, default=n)
    args = cli.parse_args()
    os.umask(0o077)
    if (args.out.stat().st_mode & 0o077 or args.held_n <= 0
            or min(args.fit_n, args.develop_n) < 0):
        raise ValueError("private output directory, positive holdout and nonnegative fit sizes required")
    train, dev = publisher(args.train, TRAIN), publisher(args.dev, DEV)
    ids, words, keys, pins = inventory(args.reserve)
    blocked = reserve(train + dev, ids, words, keys)
    initial = len(blocked), len(keys)
    held_source = train if args.held_publisher == "train" else dev
    pending = [("held", held_source, args.held_n), ("development", train, args.develop_n),
               ("fit", train, args.fit_n)]
    pending = [(role, rows, n) for role, rows, n in pending if n > 0]
    counts, groups = {}, {}
    earlier_supports = set()
    for role, rows, n in pending:
        group, counts[role] = qualify(rows, blocked, keys, earlier_supports, n, "kam-rare-attention-v1-" + role)
        groups[role] = group
    ready = all(len(groups[role]) == n for role, _, n in pending)
    status = {"qualified": ready, "counts": counts, "pinned_manifest_count": len(pins),
              "held_publisher_member": args.held_publisher, "cross_role_support_protected": True,
              "requested_roles": {role: n for role, _, n in pending},
              "prior_question_ids": len(ids), "prior_identity_keys": list(initial),
              "train_sha256": TRAIN, "dev_sha256": DEV}
    with (args.out / "qualification.safe.json").open("x") as out:
        json.dump(status, out, sort_keys=True)
        out.write("\n")
    if ready:
        with (args.out / "reserved-sources.private.json").open("x") as out:
            json.dump(pins, out)
        for role, group in groups.items():
            with (args.out / (role + ".private.json")).open("x") as out:
                json.dump({"rows": group}, out, ensure_ascii=False, separators=(",", ":"))
                out.write("\n")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
