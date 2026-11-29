#!/usr/bin/env python3
"""Extend frozen compact candidates to 8K without changing the original suffix."""
import argparse
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_compact_retrieve_read import WIDTH as SHORT, prepare, select
from prepare_kam_evidence_loss import read
from prepare_kam_native_generation import CHUNKS, WIDTH

PROTOCOL = "kam-native-compact-width-padding-v1"
DIRECTORY = "compact-width-padding"
SELECTION = "annotated"


def select_annotated(row, displayed, status, fit):
    return {SELECTION: select(row, displayed, status, fit)[SELECTION]}


def prepare_padding(root, work, target):
    reference = work / "compact-retrieve-read" / "manifest.json"
    base = read(reference)
    prepare(root, work, target, selector=select_annotated, modes=(SELECTION,), directory=DIRECTORY,
            protocol=PROTOCOL, extra={"compact_reference_sha256": digest(reference)},
            width=WIDTH, preserve_suffix_from=SHORT)
    manifest = work / DIRECTORY / "manifest.json"
    result = read(manifest)
    assert result["width"] == WIDTH and result["preserve_suffix_from"] == SHORT == base["width"]
    start = result["fixed_prefix_tokens"]
    assert 0 < start < 128
    delta = WIDTH - SHORT
    short_path = reference.with_name(f"tokens-{SELECTION}.json")
    long_path = manifest.with_name(f"tokens-{SELECTION}.json")
    assert digest(short_path) == base["input_sha256"][SELECTION]
    assert digest(long_path) == result["input_sha256"][SELECTION]
    cases = result["cases"]
    assert len(cases) == 116 and len(cases) == len(base["cases"])
    for row, original in zip(cases, base["cases"], strict=True):
        assert all(row[key] == original[key] for key in ("id", "family", "depth", "terminal_missing"))
        assert all(row["coverage"][status][SELECTION] == original["coverage"][status][SELECTION]
                   for status in row["coverage"])
    short, long = read(short_path), read(long_path)
    assert len(short) == len(long) == 232
    for before, after in zip(short, long, strict=True):
        assert all(before[key] == after[key] for key in ("id", "status", "answers"))
        a, b = before["ids"], after["ids"]
        assert len(b) - len(a) == delta
        assert b[:start] == a[:start] and b[start + delta:] == a[start:]
    result.update(chunks=CHUNKS, exact_extension_checks=len(long), added_reference_tokens=delta)
    write_json(manifest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare_padding(args.root, args.work, args.target)
