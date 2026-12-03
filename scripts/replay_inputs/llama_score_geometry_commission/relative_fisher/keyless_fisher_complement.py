"""Prepare the owner-local complement of the original 48-question Fisher pool."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from keyless_fisher_source import encode_input, pin

FORMAT = "kam-mu-keyless-query-tail-v1"
PRIMARY_COUNT = 48
ROLE_COUNT = 96


def encode_text_only(tokenizer, row):
    text = {
        "question": row["question"],
        "paragraphs": [{field: paragraph[field] for field in ("title", "paragraph_text")}
                       for paragraph in row["paragraphs"]],
    }
    return encode_input(tokenizer, text)


def build(tokenizer, qualification, role, primary, primary_pin):
    if not json.loads(qualification).get("qualified"):
        raise ValueError("source qualification did not pass")
    if pin(primary) != primary_pin:
        raise ValueError("the original question pack differs from its registered source commitment")
    pool = json.loads(role)["rows"]
    identifiers = [row["id"] for row in pool]
    if (len(pool) != ROLE_COUNT or any(not isinstance(x, str) or not x for x in identifiers)
            or len(set(identifiers)) != ROLE_COUNT):
        raise ValueError("the exact 96 unique frozen question IDs are required")
    rows = sorted(pool, key=lambda row: pin(("fisher-held-v1:" + row["id"]).encode()))
    meta = {"format": FORMAT, "parent_qualification_sha256": pin(qualification),
            "parent_role_sha256": pin(role)}
    prior = {**meta, "rows": [encode_text_only(tokenizer, row) for row in rows[:PRIMARY_COUNT]]}
    if json.loads(primary) != prior:
        raise ValueError("the original 48 questions do not replay from this source or tokenizer")
    complement = [encode_text_only(tokenizer, row) for row in rows[PRIMARY_COUNT:]]
    duplicates = len(set(map(tuple, prior["rows"])) & set(map(tuple, complement)))
    if duplicates:
        raise ValueError("an encoded prompt is shared with the original 48-question pack")
    wire = (json.dumps({**meta, "rows": complement}, separators=(",", ":"), sort_keys=True) + "\n").encode()
    receipt = {"study": "kam-mu-fisher-relative-cap-v1", "rows": len(complement), "width": 256,
               "hash_range": {"start": PRIMARY_COUNT, "stop_exclusive": ROLE_COUNT, "source_size": ROLE_COUNT},
               "parent_qualification_sha256": meta["parent_qualification_sha256"],
               "parent_role_sha256": meta["parent_role_sha256"],
               "verified_original_keyless_sha256": primary_pin, "keyless_sha256": pin(wire),
               "uses_outcome_labels": False}
    return wire, receipt


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("tokenizer", "qualification", "parent-role", "primary", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--primary-pin", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    directory = args.out.stat()
    if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise ValueError("an owner-only output directory is required")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    wire, receipt = build(tokenizer, args.qualification.read_bytes(), args.parent_role.read_bytes(),
                          args.primary.read_bytes(), args.primary_pin)
    with (args.out / "fisher-complement.private.json").open("xb") as output:
        output.write(wire)
    with (args.out / "fisher-complement.safe.json").open("x") as output:
        json.dump(receipt, output, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
