"""Serialize label-free native sentence and paired answer-option presentations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

from common import bucket_for, checked, require, write
from prepare_source import label_ids, open_tokenizer
from release_e224 import LABEL_IDS, ROLES, design, pins, release, release_cli


def prompt_text(sentence, candidates, shape):
    a, b = candidates
    front, a_mark, b_mark, suffix = (shape[k] for k in ("front", "choice_separator", "choice_b_separator", "suffix"))
    text = front + sentence + a_mark + a + b_mark + b + suffix
    first = len(front)
    a_start = first + len(sentence) + len(a_mark)
    b_start = a_start + len(a) + len(b_mark)
    ranges = [(first, first + len(sentence)), (a_start, a_start + len(a)), (b_start, b_start + len(b))]
    require([text[i:j] for i, j in ranges] == [sentence, a, b] and sentence.count("_") == 1,
            "native literal sentence or blank changed")
    return text, ranges


def covered_span(text, encoded, span):
    start, stop = span
    entries = [(j, loc, encoded.ids[j]) for j, loc in enumerate(encoded.offsets)
               if loc[0] < stop and start < loc[1]]
    require(entries and all(any(a <= i < b for _, (a, b), _ in entries)
                            for i in range(start, stop) if not text[i].isspace()),
            "native absolute character carrier has an uncovered subtoken")
    return entries


def render(row, tok, cfg, lock):
    require(set(row) == {"id", "sentence", "options", "fixed_one_pass_order"} and type(row["id"]) is int
            and isinstance(row["sentence"], str) and row["fixed_one_pass_order"] in ("forward", "mirror")
            and isinstance(row["options"], list) and len(row["options"]) == 2
            and all(isinstance(s, str) and bool(s.strip()) for s in row["options"]),
            "reader row contains unexpected metadata or invalid native source")
    a, b = row["options"]
    blank = row["sentence"].index("_")
    prefix_wire, carriers = [], []
    for view, options in enumerate(((a, b), (b, a))):
        text, ranges = prompt_text(row["sentence"], options, lock["prompt"])
        encoded = tok.encode(text, add_special_tokens=False)
        require(encoded.ids and len(encoded.ids) == len(encoded.offsets)
                and tok.decode(encoded.ids, skip_special_tokens=False) == text,
                "exact no-special-token prompt roundtrip failed")
        for tail, label in zip(cfg["label_token_tail"], LABEL_IDS, strict=True):
            require(tok.encode(text + tail, add_special_tokens=False).ids == encoded.ids + [label],
                    "A/B completion retokenizes boundary")
        span, opt_a, opt_b = ranges
        blank_at = span[0] + blank
        carriers.append((covered_span(text, encoded, span), covered_span(text, encoded, (blank_at, blank_at + 1))))
        covered_span(text, encoded, opt_a)
        covered_span(text, encoded, opt_b)
        bucket_for(len(encoded.ids), cfg)
        prefix_wire.append({"id": row["id"], "view": view, "context": encoded.ids,
                            "keep": list(range(len(encoded.ids)))})
    require(carriers[0] == carriers[1], "option mirror changed absolute sentence or blank carriers")
    return prefix_wire


def generated_fixture(tok, cfg, lock):
    require(label_ids(tok, cfg) == LABEL_IDS, "not two ordered fixed letter tokens")
    test = [
        {"id": 0, "sentence": "While Zoë was carrying the bricks, _ opened the shop's door.",
         "options": ["Zoë", "René"], "fixed_one_pass_order": "mirror"},
        {"id": 1, "sentence": "The  bright tray beside _ contained two mugs.",
         "options": ["the café", "a toy stand"], "fixed_one_pass_order": "forward"},
        {"id": 2, "sentence": "_ arrived just before a taxi pulled into the quiet lane.",
         "options": ["Luca", "Ángel"], "fixed_one_pass_order": "mirror"},
    ]
    for row in test:
        actual = render(row, tok, cfg, lock)
        require([x["view"] for x in actual] == [0, 1] and actual[0]["context"] != actual[1]["context"]
                and all(v["keep"] == list(range(len(v["context"]))) for v in actual),
                "generated mirrored carrier or full mask changed")
    return {"generated_cases": len(test), "generated_mirrors": 2 * len(test),
            "special_token_insertion": False, "absolute_character_carriers": True,
            "exact_decode_roundtrip": True, "complete_full_keep_mask": True, "label_ids": LABEL_IDS}


def prepare(a):
    cfg, lock, models, qualification = design()
    release(a, lock, models)  # verify the held gate before touching any private input
    tok = open_tokenizer(a.tokenizer, cfg)
    fixture = generated_fixture(tok, cfg, lock)
    if a.fixture_only:
        require(a.role == "calibration" and a.source_root is None, "generated fixture cannot access a native source")
        print("E224 generated token fixture", write(a.output, fixture, sync=True))
        return
    require(a.source_root is not None, "native blind source root is required")
    pr = qualification["private_commitments"][a.role]
    blind = checked(a.source_root / a.role / "reader-private" / "source.json", pr["blind_source_sha256"])
    n = lock["source_role_rows"][a.role]
    require(blind["study"] == lock["source_study"] and blind["role"] == a.role and blind["rows"] == n
            and [r["id"] for r in blind["records"]] == list(range(n)), "wrong frozen visible roster")
    wire, widths, full_lengths = [], Counter(), Counter()
    for row in blind["records"]:
        for v in render(row, tok, cfg, lock):
            width = len(v["context"])
            widths[str(bucket_for(width, cfg))] += 1
            full_lengths[width] += 1
            wire.append(v)
    require(len(wire) == 2 * n, "complete half-turn pairs are required")
    a.output.mkdir(mode=0o700)
    reader = a.output / "reader-private"
    reader.mkdir(mode=0o700)
    envelope = {"study": lock["study"], "role": a.role}
    wire_pin = write(reader / "wire.json", {**envelope, "label_ids": LABEL_IDS, "rows": wire}, sync=True)
    summary = {**envelope, "rows": n, "presentations": len(wire), "label_ids": LABEL_IDS,
               "frozen_protocol_pins": pins(), "source_qualification_sha256": lock["source_qualification_sha256"],
               "source_readback_sha256": lock["source_readback_sha256"], "reader_wire_sha256": wire_pin,
               "qualified_blind_source_sha256": pr["blind_source_sha256"],
               "qualified_scorer_join_sha256": pr["scorer_join_sha256"],
               "width_buckets": dict(widths), "visible_width_min": min(full_lengths), "visible_width_max": max(full_lengths),
               "generated_fixture": fixture, "native_sentence_candidate_and_blank_offsets_exact": 2 * n,
               "scorer_role_opened": False, "held_source_opened": a.role == "held",
               "offsets_sha256": a.offset_pin, "calibration_decision_sha256": a.dev_pin}
    print("E224 blinded token role receipt", write(a.output / "role-source-receipt.json", summary, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=ROLES, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-root", type=Path)
    p.add_argument("--fixture-only", action="store_true")
    release_cli(p)
    prepare(p.parse_args())
