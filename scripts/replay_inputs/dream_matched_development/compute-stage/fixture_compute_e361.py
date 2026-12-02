"""Generated E361 numeric, owner-custody and independent estimator replay."""
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
from copy import deepcopy
from importlib.metadata import version
from math import exp, log
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import os

import numpy as np
import torch

from audit_e361 import qualification
from common_e361 import (CHECKPOINTS, CHECKS, LETTER_MODES, REGISTRY_PIN, binding, check_stage, coordinates,
                          digest, encode, inherit, read_doc, validate_wire)
from metrics_e361 import VIEWS, aligned_letter_scores, letter_diagnostics, ordinary_reduce, paired_intervals
from owner_e361 import ORDINARY_AUTH, author_labels, matched_ordinary, role_reference_payloads
from project_e361 import PLANS, Stop, blind_records, read_json, seal, split_roles
from reader_e361 import inference
from render_e361 import build


class ReversibleTokenizer:
    pad_token_id = 0
    all_special_ids = [0]
    labels = {" A": 1, " B": 2, " C": 3}

    def __len__(self):
        return 512

    def encode(self, text, **_options):
        # The miniature tokenizer registers the same stable response boundary.
        sequence, offset = [], 0
        while offset < len(text):
            pair = text[offset:offset + 2]
            if pair in self.labels:
                sequence.append(self.labels[pair])
                offset += 2
            else:
                sequence.append(ord(text[offset]) + 4)
                offset += 1
        return sequence

    def decode(self, ids, **_options):
        return "".join(" " + "ABC"[i - 1] if 1 <= i <= 3 else chr(i - 4) for i in ids)


class CpuTorch:
    cuda = Namespace(synchronize=lambda: None)

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def tensor(*args, **opts):
        return torch.tensor(*args, **{k: v for k, v in opts.items() if k != "device"})

    @staticmethod
    def arange(*args, **opts):
        return torch.arange(*args, **{k: v for k, v in opts.items() if k != "device"})

    @staticmethod
    def full(*args, **opts):
        return torch.full(*args, **{k: v for k, v in opts.items() if k != "device"})


class GeneratedTeacher:
    @staticmethod
    def model(input_ids, attention_mask, position_ids, **opts):
        assert opts == {"use_cache": False, "past_key_values": None}
        assert torch.equal(position_ids, (attention_mask.long().cumsum(-1) - 1).clamp_min(0))
        preferred = ((input_ids * attention_mask).cumsum(-1) % 3) + 1
        return Namespace(last_hidden_state=preferred[..., None].float())

    @staticmethod
    def lm_head(hidden):
        return (-torch.abs(hidden - torch.arange(512))).to(torch.bfloat16)


def stop(call, expected):
    try:
        call()
    except Stop as issue:
        assert str(issue) == expected, (str(issue), expected)
    else:
        raise AssertionError(expected)


def generated_prompts():
    return [{"ordinal": i, "turns": [f"Agent: The blue crate is at stand {i}.", "Other: Copy the stand number."],
             "question": "Code?", "options": ["One", "Three", "Two"]} for i in range(3)]


def cpu_reader(e350, stock, base, tok):
    reader_cls = e350.reader_class(stock)
    return reader_cls(GeneratedTeacher(), Namespace(context=lambda *_: None, reset=lambda: None),
                      tok, CpuTorch(), nullcontext, [1, 2, 3], base)


def generated_kernel_checks(reader, stock):
    for mode, inherited in (("full", "full"), ("hide-context", "hide-goal"), ("letter-012", "letter-012")):
        span = 3 if mode in ("full", "hide-context") else 0
        samples = stock.generated_batch(inherited, 64, span, [1, 2])
        checks, difference = reader.generated_checks(samples, 64, mode, [1, 2])
        assert set(checks) == set(CHECKS) and all(checks.values()) and difference == 0, (mode, checks, difference)
    # Visible fixture: the causal teacher peaks at class 3 from the full prefix, class 2 after evidence is withheld.
    full = [{"tokens": [1, 1, target], "prefix": 2, "chars": 1} for target in (1, 2, 3)]
    hidden = [{"tokens": [1, target], "prefix": 1, "chars": 1} for target in (1, 2, 3)]
    for rows, mode, winner in ((full, "full", 2), (hidden, "hide-context", 1)):
        packed = (rows * 3)[:8]
        compact = reader.scores(packed, 64, mode)
        dense = reader.scores(packed, 64, mode, reference=True)
        assert reader.exact(compact, dense)
        scores = [float(v.item()) for v in compact[:3]]
        assert max(range(3), key=scores.__getitem__) == winner and scores.count(max(scores)) == 1


def fake_case(phase, folder, reader, stock, tok, tokenizer_files):
    folder.mkdir(mode=0o700)
    blind, results = folder / "blind", folder / "results"
    blind.mkdir(mode=0o700)
    results.mkdir(mode=0o700)
    raw, receipt = build(generated_prompts(), tok, tokenizer_files, phase, n=3)
    seal(blind / "blind-wire.json", raw)
    receipt_pin = seal(blind / "reader-receipt.json", encode(receipt))
    rows = read_json(raw)
    changed = deepcopy(rows)
    changed[0]["answer"] = "OWNER_ONLY"
    stop(lambda: validate_wire(changed, receipt, phase, n=3), "numeric-row-shape-or-coordinate-changed")

    memory = {"peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048}
    scores, timing = inference(reader, stock, rows, receipt, phase, monotonic(), lambda: memory, n=3)
    pick = receipt["physical_geometry"][0]["mode"]
    assert any(t["mode"] == pick for t in timing)
    assert [(r["ordinal"], r["mode"], r["solution"]) for r in scores] == coordinates(phase, 3)

    occupied = [(g["mode"], g["width"], g["batches"]) for g in receipt["physical_geometry"] if g["batches"]]
    registry = {key: {"adapter_sha256": None if slot == 0 else "a" * 64,
                      "model_fingerprints": f"generated-{slot}"} for slot, key in enumerate(CHECKPOINTS)}
    for k, name in enumerate(CHECKPOINTS):
        local = results / f"run-{k:02d}"
        local.mkdir(mode=0o700)
        bound = binding(phase, receipt_pin, k)
        physical_lanes = [{"mode": m, "width": w, "batches": b, "generated_checks": dict.fromkeys(CHECKS, True),
                           "reference_max_delta": 0., "seconds": [.001, .002]} for m, w, b in occupied]
        projected = 1. + 1.30 * sum((b + 1)*.002 for _, _, b in occupied) + 60.
        admission = seal(local / "admission.json", encode({**bound, "passed": True, "memory": memory,
                         "native_wire_opened_before_admission": False, "setup_s": 1., "projected_s": projected,
                         "cells": physical_lanes}))
        prediction = seal(local / "predictions.json", encode({**bound, "status": "complete",
                          "admission_sha256": admission, "rows": scores, "source_wire_sha256": digest(raw),
                          "letter_token_ids": [1, 2, 3], "base_checkpoint_registry_sha256": REGISTRY_PIN,
                          "adapter_sha256": registry[name]["adapter_sha256"], "memory": memory,
                          "width_timing": timing,
                          "model_fingerprints_sha256": digest(f"generated-{k}".encode()),
                          "application_s": max(5., sum(sum(t["seconds"]) for t in timing) + 1.)}))
        seal(local / "terminal.json", encode({**bound, "status": "complete", "gold_accessed": False,
                    "admission_sha256": admission, "predictions_sha256": prediction, "responses": len(scores)}))
    qualify = lambda: qualification(blind, phase, receipt_pin, results, registry, tokenizer_files, n=3)
    safe, values, _ = qualify()
    assert len(values) == 7 and all(got == scores for got in values)
    assert safe["scores_per_checkpoint"] == 18 and safe["gold_accessed"] is False
    path = results / "run-06" / "terminal.json"
    original = path.read_bytes()
    crossed = read_json(original)
    crossed["gold_accessed"] = True
    path.write_bytes(encode(crossed))
    stop(qualify, "DREAM-seven-completed-blind-terminals-required")
    path.write_bytes(original)
    score_path = results / "run-06" / "predictions.json"
    corrupt = score_path.read_bytes()
    score_path.write_bytes(corrupt + b" ")
    stop(qualify, "private-file-hash-or-size-changed")
    score_path.write_bytes(corrupt)
    return values


def reduce_fixture():
    y = [0, 1, 2, 0, 1]
    block = [[0, 1], [2], [3, 4]]
    sensitivity = [[0, 1, 3, 4], [2]]
    score_rows = []
    for k in range(7):
        records = []
        for i, mode, j in coordinates("ordinary", len(y)):
            best = y[i] if k in (1, 3, 5) and mode == "full" else (y[i] + 1) % 3
            records.append({"ordinal": i, "mode": mode, "solution": j, "chars": 1, "target_tokens": 1,
                            "logprob_sum": -1. if j == best else -3.})
        score_rows.append(records)
    output = ordinary_reduce(score_rows, y, block, sensitivity, n=len(y), draws=8192)
    assert output["primary_full_accuracy"]["passes"] and output["primary_full_accuracy"]["point"] == 1.0
    assert output["primary_full_accuracy"]["paired_primary_component_interval_95"] == [1.0, 1.0]
    expected_nll = log(1 + 2 * exp(-2))
    assert abs(output["per_reader_in_slot_order"][1]["metrics"]["full/option_nll"] - expected_nll) < 1e-15
    assert output["per_reader_in_slot_order"][1]["metrics"]["visibility/full_minus_withheld_accuracy"] == 1.0
    example = np.ones((3, 1))
    draws = np.array([[0, 0], [1, 1], [1, 0]])
    normal, fixed = paired_intervals(example, np.array([0, 0, 1]), 3, draws)
    assert normal[0].tolist() == [1., 1.] and fixed[0,0] < 1. < fixed[0,1]
    conflicting = [row.copy() for row in score_rows[0]]
    conflicting[2], conflicting[3] = conflicting[3], conflicting[2]
    stop(lambda: ordinary_reduce([conflicting] + score_rows[1:], y, block, sensitivity, n=5, draws=8),
         "DREAM-ordinary-score-shape-or-order-changed")


def custody_fixture():
    caller = Namespace(phase="ordinary", authorization=ORDINARY_AUTH)
    def bad_terminal(_):
        raise Stop("fake-seven-qualifier-failure")

    def never_open(_):
        raise AssertionError("opened any native blob before seven verified predictions")

    stop(lambda: matched_ordinary(caller, rune=bad_terminal, opened=never_open), "fake-seven-qualifier-failure")
    caller.phase = "letters"
    stop(lambda: matched_ordinary(caller, rune=bad_terminal, opened=never_open),
         "ordinary-gold-join-needs-separate-owner-authorization")

    authored = [[["D: Generated."], [{"question": "Generated?", "choice": ["X", "Y", "Z"], "answer": "Y"}], "ID"]]
    raw = encode(authored)
    prompts, groups, broad, count = blind_records(authored, 1, 1)
    parent = {"source_sha256": digest(raw), "group_counts": count}
    grouped = {"primary": groups, "bare_stem": broad}
    roles = split_roles(groups, broad)
    assert author_labels(raw, parent, prompts, grouped, roles, dialogues=1, count=1) == [1]
    bad = deepcopy(authored)
    bad[0][1][0]["answer"] = "missing"
    changed = encode(bad)
    stop(lambda: author_labels(changed, {**parent, "source_sha256": digest(changed)}, prompts,
                               grouped, roles, dialogues=1, count=1), "DREAM-author-answer-missing-or-ambiguous-exact-choice")


def parity_fixture(existing):
    primary = [[0], [1], [2]]
    roles = split_roles(primary, primary, counts=(1, 1, 1))
    references = role_reference_payloads(existing, primary, roles, native=3, min_assessment=1)
    assert set(references) == {"slope_fit", "calibration", "assessment"}
    assert sorted(row["ordinal"] for role in references.values() for row in role["rows"]) == [0, 1, 2]
    assert all(len(row["models"]) == 7 for role in references.values() for row in role["rows"])
    broken = deepcopy(roles)
    broken["roles"]["assessment"] = broken["roles"]["calibration"]
    stop(lambda: role_reference_payloads(existing, primary, broken, native=3, min_assessment=1),
         "DREAM-E359-group-roles-overlap-or-omit-native-rows")
    logical = [1, 3, 2]
    cooked = [{"ordinal": i, "mode": mode, "solution": slot, "logits": [logical[j] for j in VIEWS[mode]]}
              for i, mode, slot in coordinates("letters", 3)]
    assert all(item[mode] == logical for item in aligned_letter_scores(cooked, 3) for mode in LETTER_MODES)
    results = letter_diagnostics([cooked] * 7, [1, 1, 1], n=3)
    assert all(m["aligned_six_accuracy"] == m["all_six_strict_accuracy"] == m["even_odd_agreement"] == 1.
               for m in results["per_reader_in_slot_order"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    for place in ("e350", "e346", "e334"):
        parser.add_argument("--" + place, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    check_stage()
    e350, stock, base = inherit(args)
    tok = ReversibleTokenizer()
    reader = cpu_reader(e350, stock, base, tok)
    generated_kernel_checks(reader, stock)
    with TemporaryDirectory(prefix="e361-generated-compute-") as directory:
        root = Path(directory)
        fake_case("ordinary", root / "ordinary", reader, stock, tok, base.TOKENIZER_FILES)
        results = fake_case("letters", root / "letters", reader, stock, tok, base.TOKENIZER_FILES)
        parity_fixture(results)
    if args.tokenizer is not None:
        assert version("tokenizers") == "0.22.2" and version("transformers") == "5.14.0"
        from transformers import AutoTokenizer
        base.verify_tokenizer(args.tokenizer)
        official = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        templates = generated_prompts()
        prompts = [{**templates[i % len(templates)], "ordinal": i} for i in range(2040)]
        for phase in ("ordinary", "letters"):
            _, receipt = build(prompts, official, base.TOKENIZER_FILES, phase)
            assert receipt["letter_token_ids"] == [362, 426, 356] and receipt["scoring_rows"] == 12240
        print("Both full-sized generated phases passed the exact pinned Llama tokenizer and stable ABC IDs.")
    reduce_fixture()
    custody_fixture()
    print("E361 generated CPU: positive teacher, exact compact/full-vocabulary queries, two seven-terminal phases, 8192 draw scoring, guarded key and role separation passed.")


if __name__ == "__main__":
    main()
