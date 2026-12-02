"""Encode exact native continuation requests without accessing the scorer role."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

from common import bucket_for, checked, require, write
from prepare_source import open_tokenizer
from release_e233 import ROLES, design, gate_cli, pins, release


class StructuralStop(ValueError):
    """A designated safe input-compatibility reason, with no source row text."""


def need(ok, code):
    if not ok:
        raise StructuralStop(code)


def render(sentence, options):
    need(isinstance(sentence, str) and sentence.count("_") == 1, "blank_count_not_one")
    need(isinstance(options, list) and len(options) == 2 and all(isinstance(x, str) and bool(x.strip()) for x in options),
         "malformed_candidate_strings")
    left, right = sentence.split("_")
    suffix = right.strip()
    need(bool(suffix), "empty_native_suffix")
    return (left + options[0], left + options[1]), " " + suffix


def encode_pair(tok, prefix, suffix):
    # Causal harness moves any trailing prefix spaces into the target.
    stem = prefix.rstrip()
    need(bool(stem), "empty_candidate_prefix")
    tail = prefix[len(stem):] + suffix
    a = tok.encode(stem, add_special_tokens=False).ids
    whole = tok.encode(stem + tail, add_special_tokens=False).ids
    need(bool(a) and len(whole) > len(a), "empty_token_prefix_or_suffix")
    need(whole[:len(a)] == a, "whole_prefix_token_alignment_failed")
    b = whole[len(a):]
    need(not any(x >= 128000 for x in whole), "unexpected_special_token_in_native_text")
    need(tok.decode(a, skip_special_tokens=False) == stem and tok.decode(b, skip_special_tokens=False) == tail
         and tok.decode(whole, skip_special_tokens=False) == prefix + suffix, "exact_encoding_roundtrip_failed")
    return a, b


def encode_item(tok, row, cfg):
    require(set(row) == {"id", "sentence", "options", "fixed_one_pass_order"} and type(row["id"]) is int,
            "blinded WinoGrande schema changed")
    prefixes, suffix = render(row["sentence"], row["options"])
    pair = []
    for i, prefix in enumerate(prefixes):
        context, target = encode_pair(tok, prefix, suffix)
        n = len(context) + len(target) - 1
        need(0 < n <= cfg["bucket_ceilings"][-1], "physical_token_ceiling_exceeded")
        pair.append({"id": row["id"], "candidate": i, "context": context, "target": target})
    return pair


def generated_token_fixture(tok, cfg):
    test = [
        {"id": 0, "sentence": "Zoë saw _ just before the rain.", "options": ["Lúca", "the café owner"],
         "fixed_one_pass_order": "forward"},
        {"id": 1, "sentence": "_  carried the shiny books around." , "options": ["Mia ", "Marius"],
         "fixed_one_pass_order": "reverse"},
        {"id": 2, "sentence": "A friend asked _ ...", "options": ["Ana", "Vicente"],
         "fixed_one_pass_order": "forward"},
    ]
    dims = 0
    for row in test:
        x = encode_item(tok, row, cfg)
        y = encode_item(tok, dict(row, options=row["options"][::-1]), cfg)
        require(all((a["context"], a["target"]) == (b["context"], b["target"]) for a, b in zip(x, y[::-1], strict=True)),
                "switching candidate position changed token continuation")
        dims += len(x)
    try:
        render("_ ", ["a", "b"])
    except StructuralStop as exc:
        require(str(exc) == "empty_native_suffix", "incompatible source stop changed")
    else:
        raise AssertionError("empty suffix admitted")
    return {"generated_only": True, "source_cases": 3, "exact_candidate_splits": dims, "option_order_map_exact": True,
            "trailing_prefix_whitespace_and_unicode_checked": True, "empty_suffix_rejected": True}


def prepare(a):
    cfg, lock, _, qualified = design()
    release(a, lock)
    tok = open_tokenizer(a.tokenizer, cfg)
    fixture = generated_token_fixture(tok, cfg)
    if a.fixture_only:
        require(a.role == "calibration" and a.source_root is None,
                "source role cannot be requested by a generated fixture")
        print("E233 generated token fixture", write(a.output, fixture, sync=True))
        return 0

    require(a.source_root is not None, "qualified source custody is required")
    qual = qualified["private_commitments"][a.role]
    reader = checked(a.source_root / a.role / "reader-private" / "source.json", qual["blind_source_sha256"])
    n = lock["role_counts"][a.role]
    require(reader["study"] == lock["source_study"] and reader["role"] == a.role and reader["rows"] == n
            and [r["id"] for r in reader["records"]] == list(range(n)), "qualified source coordinates changed")
    mismatched = Counter()
    wires = []
    buckets = defaultdict(list)
    suffix_equal = 0
    for r in reader["records"]:
        try:
            pair = encode_item(tok, r, cfg)
        except StructuralStop as failure:
            mismatched[str(failure)] += 1
            continue
        suffix_equal += int(pair[0]["target"] == pair[1]["target"])
        for q in pair:
            rounded = bucket_for(len(q["context"]) + len(q["target"]) - 1, cfg)
            buckets[rounded].append(len(q["target"]))
        wires.extend(pair)
    envelope = {"study": lock["study"], "role": a.role}
    src = {**envelope, "rows": n, "requests": 2 * n, "frozen_protocol_pins": pins(),
           "source_qualification_sha256": lock["source_qualification_sha256"],
           "qualified_blind_source_sha256": qual["blind_source_sha256"], "qualified_scorer_join_sha256": qual["scorer_join_sha256"],
           "calibration_decision_sha256": a.calibration_pin, "gold_role_opened": False,
           "held_blind_source_opened": a.role == "held", "incompatible_source_rows": sum(mismatched.values()),
           "locked_incompatibility_counts": dict(mismatched), "exact_prefix_splits": len(wires),
           "suffix_token_lists_equal_between_candidates": suffix_equal, "no_truncation_or_special_tokens": True,
           "official_preprocessor_git_blob_sha1": lock["preprocessor_git_blob_sha1"], "generated_fixture": fixture}
    a.output.mkdir(mode=0o700)
    if mismatched:
        print("E233 structural source stop", write(a.output / "role-source-receipt.json",
                                                    {**src, "status": "stopped", "reader_wire_created": False}, sync=True))
        return 2
    require(len(wires) == n * 2, "source denominator changed after candidate encoding")
    destination = a.output / "reader-private"
    destination.mkdir(mode=0o700)
    wire_pin = write(destination / "wire.json", {**envelope, "rows": wires}, sync=True)
    shapes = [{"ceil": w, "rows": len(z), "max_target_tokens": max(z)} for w, z in sorted(buckets.items())]
    src.update({"status": "qualified", "reader_wire_created": True, "reader_wire_sha256": wire_pin, "shapes": shapes})
    print("E233 token role bound", write(a.output / "role-source-receipt.json", src, sync=True))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=ROLES, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--source-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fixture-only", action="store_true")
    gate_cli(p)
    raise SystemExit(prepare(p.parse_args()))
