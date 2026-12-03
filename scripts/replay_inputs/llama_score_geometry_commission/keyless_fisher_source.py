"""Prepare owner-local label-free query-tail inputs from a qualified text pool."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from transformers import AutoTokenizer


def pin(payload):
    return sha256(payload).hexdigest()


def encode_input(tokenizer, row):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    question = encode("\nQuestion: " + row["question"] + "\nAnswer:")
    context = []
    for i, para in enumerate(row["paragraphs"], 1):
        context.extend(encode(f"\nPassage {i}. " + para["title"] + "\n" + para["paragraph_text"]))
    width = 256 - len(question) - len(prefix)
    if width < 128 or len(context) < width:
        raise ValueError("qualified question outside the frozen token fence")
    return prefix + context[:width] + question


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("tokenizer", "qualification", "parent-role", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--count", type=int, default=48)
    opts = cli.parse_args()
    os.umask(0o077)
    if opts.out.stat().st_mode & 0o077:
        raise ValueError("private output directory required")
    decision = opts.qualification.read_bytes()
    if not json.loads(decision)["qualified"]:
        raise ValueError("source qualification did not pass")
    source = opts.parent_role.read_bytes()
    rows = sorted(json.loads(source)["rows"], key=lambda r: pin(("fisher-held-v1:" + r["id"]).encode()))
    if not 1 <= opts.count <= len(rows):
        raise ValueError("requested count outside the sealed role")
    tokenizer = AutoTokenizer.from_pretrained(opts.tokenizer, local_files_only=True)
    output = {"format":"kam-mu-keyless-query-tail-v1", "parent_qualification_sha256":pin(decision),
              "parent_role_sha256":pin(source),
              "rows":[encode_input(tokenizer, row) for row in rows[:opts.count]]}
    wire = (json.dumps(output, separators=(",", ":"), sort_keys=True) + "\n").encode()
    with (opts.out / "fisher-held.private.json").open("xb") as f:
        f.write(wire)
    with (opts.out / "fisher-held.safe.json").open("x") as f:
        json.dump({"rows": opts.count, "width":256, "parent_qualification_sha256":pin(decision),
                   "keyless_sha256":pin(wire), "uses_outcome_labels":False}, f, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
