"""Classify leading response tokens from an already closed engineering result."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

ROLE_PIN = "0c6e7f14e516e5d70957490e8108b5f69070ac2657bfd478f68fd019a8199d92"
WORKER_PIN = "c29269ccef88a3df794da050f640536d1bc81fdfb0f3af75a2783a4ebf713cab"
GRADE_PIN = "aae97d84356be484c727ac5603b754b7c01b80279fec1c852946f650fd85f36e"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


def require(value, message):
    if not value:
        raise ValueError(message)


def verified(path, pin, maximum, *, private=False):
    require(type(pin) is str and PIN.fullmatch(pin), "a registered exact receipt is required")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        meta = os.fstat(handle.fileno())
        require(stat.S_ISREG(meta.st_mode) and 0 < meta.st_size <= maximum, "invalid file extent")
        if private:
            require(stat.S_IMODE(meta.st_mode) == 0o600 and meta.st_uid == os.geteuid(), "private score custody changed")
        data = handle.read(maximum + 1)
    require(len(data) == meta.st_size and sha256(data).hexdigest() == pin, "an exact registered file changed")
    return data


def token_class(token_id, token_text):
    if token_id in (128001, 128009):
        return "terminal"
    if token_text in ("A", "B", "C"):
        return "bare_choice_letter"
    if token_text in (" A", " B", " C"):
        return "space_prefixed_choice_letter"
    if token_text and token_text.isspace():
        return "whitespace"
    text = token_text.lstrip(" ")
    if text == "The":
        return "word_The"
    if text == "Answer":
        return "word_Answer"
    if text[:1] in "0123456789" and text:
        return "decimal_start"
    if text and text[0].isalpha():
        return "other_word_start"
    return "other"


def analyze(worker, tape, grade, tokenizer):
    require(worker["job_id"] == tape["job_id"] == grade["job_id"] == "54248741"
            and worker["issuance_sha256"] == grade["source_issuance_sha256"] == ROLE_PIN
            and worker["owner_orientation_opened"] is False
            and grade["worker_receipt_sha256"] == WORKER_PIN
            and grade["worker_tape_sha256"] == worker["score_tape_sha256"]
            and grade["texas_role_opened"] is grade["individual_records_exported"] is False
            and worker["model"]["tokenizer_sha256"] == TOKENIZER_PIN,
            "the closed untouched Ohio reader receipts must agree")
    rows = tape["records"]
    require(type(rows) is list and len(rows) == len({r["id"] for r in rows}) == 864
            and all(type(r["top1_token_id"]) is int and 0 <= r["top1_token_id"] < 128256 for r in rows),
            "the entire sealed stock tape must remain present")
    counts = Counter(row["top1_token_id"] for row in rows)
    categories = Counter()
    for token_id, count in counts.items():
        surface = tokenizer.decode([token_id], skip_special_tokens=False)
        categories[token_class(token_id, surface)] += count
    return {"study": "kam-ohio-engineering-first-token-classes-v1", "scope": "closed Ohio engineering follow-up",
            "views": 864, "category_counts": dict(categories), "worker_receipt_sha256": WORKER_PIN,
            "aggregate_grade_sha256": GRADE_PIN, "tokenizer_sha256": TOKENIZER_PIN,
            "owner_orientation_opened": False, "additional_model_executed": False, "individual_records_exported": False}


def main():
    from tokenizers import Tokenizer

    ap = ArgumentParser(description=__doc__)
    for key in ("worker", "tape", "grade", "tokenizer", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    args = ap.parse_args()
    worker = json.loads(verified(args.worker, WORKER_PIN, 65536, private=True))
    tape = json.loads(verified(args.tape, worker["score_tape_sha256"], 2**22, private=True))
    grade = json.loads(verified(args.grade, GRADE_PIN, 2**20, private=True))
    tokenizer = Tokenizer.from_str(verified(args.tokenizer, TOKENIZER_PIN, 2**24).decode())
    result = analyze(worker, tape, grade, tokenizer)
    data = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    require(not os.path.lexists(args.out), "new aggregate path required")
    with NamedTemporaryFile(prefix=".ohio-token-classes-", dir=args.out.parent) as pending:
        os.fchmod(pending.fileno(), 0o600)
        pending.write(data)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, args.out, follow_symlinks=False)
    print(sha256(data).hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
