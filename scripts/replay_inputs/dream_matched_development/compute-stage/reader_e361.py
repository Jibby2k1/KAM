"""Run one frozen DREAM RTX reader after independent phase-specific generated admission."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import monotonic

from common_e361 import (CHECKPOINTS, CHECKS, MAX_WIRE, PROJECTION_MAX, REGISTRY_PIN, RUN_FILES,
                          batches, binding, check_stage, coordinates, digest, encode, good_memory,
                          inherit, positive, private_dir, read_doc, require, validate_receipt, validate_wire)
from project_e361 import PLANS, Stop, seal


def inherited_mode(mode):
    return "hide-context" if mode == "hide-dialogue" else mode


def generated(reader, stock, receipt, start, memory):
    cells = []
    pair = receipt["letter_token_ids"][:2]
    for spec in receipt["physical_geometry"]:
        if not spec["batches"]:
            continue
        stock.guard(start, memory)
        mode, width = spec["mode"], spec["width"]
        inherited = inherited_mode(mode)
        rows = stock.generated_batch("hide-goal" if inherited == "hide-context" else inherited,
                                     width, spec["maximum_solution_span"], pair)
        checks, difference = reader.generated_checks(rows, width, inherited, pair)
        reader.timed(rows, width, inherited)
        seconds = [reader.timed(rows, width, inherited)[1] for _ in range(2)]
        cells.append({"mode": mode, "width": width, "batches": spec["batches"], "generated_checks": checks,
                      "reference_max_delta": difference, "seconds": seconds})
    setup = monotonic() - start
    projection = setup + 1.30 * sum((cell["batches"] + 1) * max(cell["seconds"]) for cell in cells) + 60.0
    peak = memory()
    go = (good_memory(peak) and 0 < setup < projection <= PROJECTION_MAX and bool(cells) and
          all(stock.number(cell["reference_max_delta"]) and 0 <= cell["reference_max_delta"] <= .125 and
              set(cell["generated_checks"]) == set(CHECKS) and all(x is True for x in cell["generated_checks"].values())
              and all(positive(t) for t in cell["seconds"]) for cell in cells))
    return {"setup_s": setup, "projected_s": projection, "memory": peak, "passed": go, "cells": cells,
            "native_wire_opened_before_admission": False}


def inference(reader, stock, wire, receipt, phase, start, memory, n=None):
    outputs = {}
    clocks = defaultdict(list)
    for mode, width, real, physical in batches(wire, phase):
        stock.guard(start, memory)
        key = (mode, width)
        values, seconds, raw = reader.timed(physical, width, inherited_mode(mode))
        require(len(values) == len(physical) and positive(seconds), "invalid-synchronized-DREAM-batch")
        if not clocks[key]:
            repeated, _, repeat = reader.timed(physical, width, inherited_mode(mode))
            require(values == repeated and reader.exact(raw, repeat), "first-DREAM-batch-not-repeat-exact")
        clocks[key].append(seconds)
        for row, scored in zip(real, values[:len(real)], strict=True):
            index = (row["ordinal"], mode, row["solution"])
            fields = {"ordinal": index[0], "mode": mode, "solution": index[2]}
            if mode in PLANS:
                fields.update(logprob_sum=scored[0], target_tokens=scored[1], chars=row["chars"])
                require(scored[1] == len(row["tokens"]) - row["prefix"], "stock-candidate-suffix-count-changed")
            else:
                fields["logits"] = scored
            require(index not in outputs, "duplicate-DREAM-native-score")
            outputs[index] = fields
    keys = coordinates(phase) if n is None else coordinates(phase, n)
    require(set(outputs) == set(keys), "incomplete-official-DREAM-native-score")
    timers = []
    for row in receipt["physical_geometry"]:
        if row["batches"]:
            mode, width = (row[field] for field in ("mode", "width"))
            times = clocks[(mode, width)]
            require(len(times) == row["batches"], "native-timing-roster-changed")
            timers.append({"mode": mode, "width": width, "seconds": times, "first_native_batch_repeat_exact": True})
    return [outputs[key] for key in keys], timers


def run(args, out):
    start = monotonic()
    check_stage()
    e350_reader, stock, base = inherit(args)
    common, engine, load, adapters = base.load_parent(args.e314)
    import torch

    cfg = common.plan()
    engine.require_runtime(cfg, torch)
    assignment = base.assigned(cfg)
    require(tuple(common.model_key(item) for item in assignment) == CHECKPOINTS, "frozen-seven-DREAM-slot-order-changed")
    fixed = binding(args.phase, args.reader_receipt_sha256, args.slot)
    registry = common.pins(cfg)
    base.verify_tokenizer(args.model / "model", cfg["tokenizer_files"])
    private_dir(args.blind)
    require({path.name for path in args.blind.iterdir()} == {"reader-receipt.json", "blind-wire.json"},
            "compute-bundle-contains-nonnumeric-source-material")
    receipt, _ = read_doc(args.blind / "reader-receipt.json", 65536, args.reader_receipt_sha256)
    validate_receipt(receipt, args.phase, base.TOKENIZER_FILES)
    model, tok, stack, actual = load.load_checkpoint(args.model, *assignment[args.slot])
    try:
        engine.authenticate_loaded(cfg, model, tok, actual, registry[fixed["model_key"]])
        reader = e350_reader.reader_class(stock)(model, stack, tok, torch, adapters.mixed_precision,
                                                  receipt["letter_token_ids"], base)
        memory = lambda: engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        admission = generated(reader, stock, receipt, start, memory)
        apin = seal(out / "admission.json", encode({**fixed, **admission}))
        terminal = {**fixed, "admission_sha256": apin, "gold_accessed": False}
        if not admission["passed"]:
            seal(out / "terminal.json", encode({**terminal, "status": "generated-admission-stop",
                                                "predictions_sha256": None, "responses": 0}))
            return 2
        raw, _ = read_doc(args.blind / "blind-wire.json", MAX_WIRE, receipt["blind_wire_sha256"])
        validate_wire(raw, receipt, args.phase, tok=tok)
        scores, timing = inference(reader, stock, raw, receipt, args.phase, start, memory)
        stock.guard(start, memory)
        predictions = {**fixed, "status": "complete", "admission_sha256": apin, "rows": scores,
                       "source_wire_sha256": receipt["blind_wire_sha256"], "letter_token_ids": receipt["letter_token_ids"],
                       "base_checkpoint_registry_sha256": REGISTRY_PIN, "adapter_sha256": actual["adapter_sha256"],
                       "model_fingerprints_sha256": digest(actual["model_fingerprints"].encode()),
                       "memory": memory(), "application_s": monotonic() - start, "width_timing": timing}
        ppin = seal(out / "predictions.json", encode(predictions))
        stock.guard(start, memory)
        seal(out / "terminal.json", encode({**terminal, "status": "complete", "predictions_sha256": ppin,
                                            "responses": len(scores)}))
        require({f.name for f in out.iterdir()} == RUN_FILES, "result-file-roster-changed")
        print(f"DREAM {args.phase} slot {args.slot} complete ({len(scores)} blind scores).", flush=True)
        return 0
    finally:
        stack.close()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("e350", "e346", "e334", "e314", "model", "blind", "results"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--reader-receipt-sha256", required=True)
    cli.add_argument("--phase", choices=("ordinary", "letters"), required=True)
    cli.add_argument("--slot", type=int, choices=range(7), required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        private_dir(args.results)
        out = args.results / f"run-{args.slot:02d}"
        out.mkdir(mode=0o700)
        raise SystemExit(run(args, out))
    except (Stop, ValueError, OSError, TypeError, KeyError, RuntimeError):
        raise SystemExit(f"E361 {args.phase} slot {args.slot} stopped at a runtime or custody gate.") from None
