"""Verify the pre-option row on all sealed WikiSQL cases without model inference."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path

from tokenizers import Tokenizer

from native_intervene import HELD_PAIRS, read_json
from native_short_intervene import load_short_layout
from preoption_boundary import verify_preoption_row
from residual_patch import STRICT_LAYOUT_SHA256, owner_directory, write_json


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    owner_directory(args.source)
    owner_directory(args.stage)
    layout, layout_sha = read_json(args.source / "short.safe.json")
    parent, parent_sha = read_json(args.source / "layout.safe.json")
    wire, wire_sha = read_json(args.source / "short.wire.private.json", private=True)
    key, key_sha = read_json(args.source / "short.key.private.json", private=True)
    if layout_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("pre-option coordinates require the original strict six-foil layout")
    with args.tokenizer.open("rb") as handle:
        tokenizer_sha = file_digest(handle, "sha256").hexdigest()
    if tokenizer_sha != layout["tokenizer_sha256"]:
        raise ValueError("pre-option coordinates need the original registered tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cases = load_short_layout(layout, wire, wire_sha, key, key_sha, parent, parent_sha)
    if len(cases) != HELD_PAIRS or not all(case["eligible"] for case in cases):
        raise ValueError("the full qualified WikiSQL cohort is required")

    prefix_lengths, future_lengths = [], []
    for case, wire_row, key_row in zip(cases, wire["rows"], key["rows"], strict=True):
        position = verify_preoption_row(wire_row, key_row, tokenizer)
        if not 0 <= position < case["width"] - 1:
            raise ValueError("pre-option position lies outside the same causal input")
        prefix_lengths.append(position + 1)
        future_lengths.append(case["width"] - position - 1)

    write_json(args.stage / "preoption-boundary.safe.json", {
        "protocol": "kam-wikisql-preoption-boundary-v1", "layout_manifest_sha256": layout_sha,
        "tokenizer_sha256": tokenizer_sha, "paired_components": len(cases),
        "causal_prefix_length_range": [min(prefix_lengths), max(prefix_lengths)],
        "tokens_after_boundary_range": [min(future_lengths), max(future_lengths)],
        "mirrored_option_prefix_exact": True, "cuda_model_scoring_performed": False,
    })


if __name__ == "__main__":
    main()
