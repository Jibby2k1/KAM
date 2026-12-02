"""Create separately authorized owner-only blind numeric DREAM wire files."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path

from common_e361 import (COMPUTE_PIN, PROSPECT_SHA, QUESTIONS, SOURCE_PIN, STUDY, check_stage, census,
                          digest, encode, inherit, phases, private_dir, read_doc, require,
                          source_receipt, validate_receipt, validate_wire)
from project_e361 import LETTERS, PLANS, Stop, seal, text_field, views


AUTH = "authorized-owner-local-E361-blind-numeric-render"


def tokenizer_encoding(tok, text):
    tokens = tok.encode(text, add_special_tokens=False)
    require(type(tokens) is list and 0 < len(tokens) < 4096 and
            tok.decode(tokens, clean_up_tokenization_spaces=False, skip_special_tokens=False) == text and
            not set(tokens).intersection(tok.all_special_ids), "strict-native-tokenizer-roundtrip-failed")
    return tokens


def letter_tokens(tok, text, prefix):
    ids = []
    for letter in LETTERS:
        suffix = " " + letter
        full = tokenizer_encoding(tok, text + suffix)
        require(len(full) == len(prefix) + 1 and full[:-1] == prefix and
                tok.decode([full[-1]], clean_up_tokenization_spaces=False, skip_special_tokens=False) == suffix,
                "candidate-letter-not-one-fixed-boundary-token")
        ids.append(full[-1])
    require(len(set(ids)) == 3, "candidate-letter-tokens-not-distinct")
    return ids


def validate_row(row, index):
    require(type(row) is dict and set(row) == {"ordinal", "turns", "question", "options"} and
            type(row["ordinal"]) is int and row["ordinal"] == index and type(row["turns"]) is list and
            bool(row["turns"]) and type(row["options"]) is list and len(row["options"]) == 3,
            "original-author-order-or-blind-text-schema-changed")
    for turn in row["turns"]:
        text_field(turn, 32768)
    text_field(row["question"], 8192)
    for option in row["options"]:
        text_field(option, 8192)


def render(rows, tokenizer, phase, n=QUESTIONS):
    require(type(rows) is list and len(rows) == n, "incomplete-official-dev-prompt-roster")
    output, rendered_hash = [], sha256()
    modes = phases(phase)
    token_ids = letter_tokens(tokenizer, "Answer:", tokenizer_encoding(tokenizer, "Answer:"))
    for i, row in enumerate(rows):
        validate_row(row, i)
        prefixes = {}
        for mode, slot, prefix, full in views(row):
            if mode not in modes:
                continue
            if mode not in prefixes:
                prefixes[mode] = tokenizer_encoding(tokenizer, prefix)
            prefix_ids = prefixes[mode]
            if mode in PLANS:
                tokens = tokenizer_encoding(tokenizer, full)
                require(tokens[:len(prefix_ids)] == prefix_ids and len(tokens) > len(prefix_ids),
                        "original-candidate-prefix-boundary-not-stable")
                offset, chars = len(prefix_ids), len(row["options"][slot])
            else:
                require(letter_tokens(tokenizer, prefix, prefix_ids) == token_ids, "author-letter-token-identity-changed")
                tokens, offset, chars = prefix_ids, None, None
            rendered_hash.update(encode([i, mode, slot, full if full is not None else prefix]))
            output.append({"ordinal": i, "mode": mode, "solution": slot, "tokens": tokens,
                           "prefix": offset, "chars": chars})
    return output, token_ids, rendered_hash.hexdigest()


def build(rows, tokenizer, tokenizer_files, phase, n=QUESTIONS):
    wire, letters, trace = render(rows, tokenizer, phase, n=n)
    raw = encode(wire)
    receipt = {"study": STUDY, "protocol_sha256": PROSPECT_SHA, "computational_protocol_sha256": COMPUTE_PIN,
               "source_receipt_sha256": SOURCE_PIN, "phase": phase, "native_rows": n, "scoring_rows": len(wire),
               "physical_geometry": census(wire, phase), "blind_wire_sha256": digest(raw),
               "tokenizer_files": tokenizer_files, "letter_token_ids": letters, "render_sha256": trace}
    validate_wire(wire, validate_receipt(receipt, phase, tokenizer_files, n=n), phase, tokenizer, n=n)
    return raw, receipt


def run(args):
    require(args.authorization == AUTH, "owner-blind-numeric-render-authorization-required")
    check_stage()
    _, _, base = inherit(args)
    private_dir(args.source)
    source = source_receipt(args.source)
    prompt_dir = args.source / "owner-private"
    private_dir(prompt_dir)
    rows, _ = read_doc(prompt_dir / "blind-prompts.owner.json", 8 << 20, source["blind_prompt_sha256"])
    base.verify_tokenizer(args.tokenizer)
    require(version("tokenizers") == "0.22.2" and version("transformers") == "5.14.0",
            "original-tokenizer-package-versions-changed")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    raw, receipt = build(rows, tokenizer, base.TOKENIZER_FILES, args.phase)
    args.output.mkdir(mode=0o700)
    require(seal(args.output / "blind-wire.json", raw) == receipt["blind_wire_sha256"], "numeric-wire-write-changed")
    return seal(args.output / "reader-receipt.json", encode(receipt))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("source", "tokenizer", "e350", "e346", "e334", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--phase", choices=("ordinary", "letters"), required=True)
    cli.add_argument("--authorization", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        print(run(args))
    except (Stop, ValueError, OSError, TypeError, KeyError, RuntimeError):
        raise SystemExit("E361 numeric render stopped at a blinded source, tokenizer or custody gate.") from None
