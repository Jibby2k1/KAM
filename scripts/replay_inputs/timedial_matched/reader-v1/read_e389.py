"""Run the seven frozen four-choice readers using the authenticated stock RTX path."""
from argparse import ArgumentParser
from itertools import combinations, product
from math import isfinite
from pathlib import Path
import re
from time import monotonic

from common_e389 import (BATCH, BLOB, LOCK, MODES, QUESTIONS, STUDY, WIDTHS,
                          digest, doc, geometry, lanes, require, stage_key, write)


REGISTRY_PIN = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
SEEDS = (731201, 731211, 731221)
SLOTS = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam", "dot")))
ANSWER_IDS = [362, 426, 356, 423]
REFERENCE_MODE = "E389-four-choice-next-token"
E361_SOURCE = "aa07faf32a277553bdbeaecbff1fcc4f761903d9be8bf7b2c6f214ade506a97d"


def binding(args, source, slot):
    return {"study": STUDY, "protocol_sha256": stage_key(), "source_sha256": source["source_sha256"],
            "reader_receipt_sha256": args.receipt_sha256, "stage_sha256": args.stage_sha256,
            "wire_sha256": source["wire_sha256"], "slot": slot, "model_key": SLOTS[slot]}


def digest_string(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validated_receipt(args):
    require(digest_string(args.stage_sha256) and digest_string(args.receipt_sha256)
            and args.blind.is_dir() and not args.blind.is_symlink(), "TimeDial custody root changed")
    record, _ = doc(args.blind / "reader-receipt.json", 20_000, args.receipt_sha256)
    expected = {"study", "protocol_sha256", "source_sha256", "tokenizer_files", "answer_token_ids",
                "rows", "wire_sha256", "geometry", "answer_key_transferred",
                "source_lock_sha256", "source_git_blob_sha1"}
    require(type(record) is dict and set(record) == expected
            and record["study"] == STUDY and record["protocol_sha256"] == stage_key()
            and digest_string(record["source_sha256"]) and digest_string(record["wire_sha256"])
            and record["source_git_blob_sha1"] == BLOB and record["source_lock_sha256"] == LOCK
            and type(record["rows"]) is int and record["rows"] == len(MODES) * QUESTIONS
            and type(record["tokenizer_files"]) is dict
            and set(record["tokenizer_files"]) == {"config.json", "tokenizer.json",
                                                   "tokenizer_config.json", "special_tokens_map.json"}
            and all(digest_string(value) for value in record["tokenizer_files"].values())
            and record["answer_key_transferred"] is False and record["answer_token_ids"] == ANSWER_IDS
            and {p.name for p in args.blind.iterdir()} == {"reader-receipt.json", "blind-wire.json"},
            "TimeDial reader receipt scope differs")
    assert_geometry(record["geometry"])
    return record


def assert_geometry(table):
    order = list(product(MODES, WIDTHS))
    totals = dict.fromkeys(MODES, 0)
    require(type(table) is list and 0 < len(table) <= len(order), "TimeDial geometry extent differs")
    previous = -1
    for row in table:
        require(type(row) is dict and set(row) == {"mode", "width", "rows", "batches"}
                and all(type(row[key]) is int for key in ("width", "rows", "batches"))
                and (row["mode"], row["width"]) in order and 0 < row["rows"] <= QUESTIONS
                and row["batches"] == (row["rows"] + BATCH - 1) // BATCH,
                "TimeDial geometry entry differs")
        index = order.index((row["mode"], row["width"]))
        require(index > previous, "TimeDial geometry order or uniqueness differs")
        totals[row["mode"]] += row["rows"]
        previous = index
    require(set(totals.values()) == {QUESTIONS}, "TimeDial mode denominator differs")


def pairwise_decisions(row):
    return tuple((a > b) - (a < b) for a, b in combinations(row, 2))


def four_choice_reader(stock):
    class Reader(stock.Reader):
        def check_scores(self, values, mode):
            torch = self.torch
            return len(values) == BATCH and all(
                value.dtype == torch.float32 and value.ndim == 1 and value.numel() == 4
                and bool(torch.isfinite(value).all()) for value in values
            )

        def decisions(self, values, rows, mode):
            return tuple(pairwise_decisions(value.tolist()) for value in values)

    return Reader


def admit(reader, stock, receipt, start, memory):
    checked = []
    for spec in receipt["geometry"]:
        stock.guard(start, memory)
        size = spec["width"]
        sample = stock.generated_batch(REFERENCE_MODE, size, 0, ANSWER_IDS)
        tests, delta = reader.generated_checks(sample, size, REFERENCE_MODE, ANSWER_IDS)
        require(set(tests) == set(stock.CHECKS) and all(flag is True for flag in tests.values())
                and isfinite(delta) and 0 <= delta <= .125, "TimeDial generated physical fidelity gate missed")
        reader.timed(sample, size, REFERENCE_MODE)
        timed = [reader.timed(sample, size, REFERENCE_MODE)[1] for _ in range(2)]
        checked.append({**spec, "checks": tests, "reference_max_abs_error": delta, "timed_seconds": timed})
    setup = monotonic() - start
    projected = setup + 1.30 * sum((row["batches"] + 1) * max(row["timed_seconds"]) for row in checked) + 60
    peak = memory()
    require(0 < setup < projected <= stock.PROJECTION_MAX and stock.good_memory(peak), "TimeDial physical budget missed")
    return {"qualification": checked, "setup_s": setup, "projected_s": projected,
            "memory": peak, "native_wire_opened_before_admission": False}


def inference(reader, stock, wire, receipt, start, memory):
    lanes_by_width = lanes(wire)
    require(geometry(lanes_by_width) == receipt["geometry"], "TimeDial projected geometry differs")
    answers = {}
    clocks = []
    for (mode, size), rows in lanes_by_width.items():
        if not rows:
            continue
        elapsed = []
        for low in range(0, len(rows), BATCH):
            stock.guard(start, memory)
            real = rows[low:low+BATCH]
            physical = real + [real[0]] * (BATCH - len(real))
            values, seconds, raw = reader.timed(physical, size, REFERENCE_MODE)
            require(isfinite(seconds) and seconds > 0 and len(values) == BATCH,
                    "TimeDial synchronized batch counters differ")
            if not elapsed:
                again, _, bits = reader.timed(physical, size, REFERENCE_MODE)
                require(again == values and reader.exact(raw, bits), "TimeDial first native batch did not replay")
            for row, pair in zip(real, values[:len(real)], strict=True):
                answers[row["ordinal"], mode] = {"ordinal": row["ordinal"], "mode": mode,
                                                "bucket": size, "logits": pair}
            elapsed.append(seconds)
        clocks.append({"mode": mode, "width": size, "batches": len(elapsed),
                       "summed_seconds": sum(elapsed), "first_batch_exact": True})
    order = list(product(range(QUESTIONS), MODES))
    require(set(answers) == set(order), "TimeDial scoring roster incomplete")
    return [answers[key] for key in order], clocks


def run(args, stock, base):
    import torch

    start = monotonic()
    source = validated_receipt(args)
    common, engine, load, adapters = base.load_parent(args.e314)
    cfg = common.plan()
    engine.require_runtime(cfg, torch)
    roster = base.assigned(cfg)
    require(tuple(common.model_key(item) for item in roster) == SLOTS and 0 <= args.slot < len(roster),
            "TimeDial frozen checkpoint roster changed")
    base.verify_tokenizer(args.model / "model", source["tokenizer_files"])
    model, tok, stack, actual = load.load_checkpoint(args.model, *roster[args.slot])
    out = args.results / f"run-{args.slot:02d}"
    out.mkdir(mode=0o700)
    try:
        registry = common.pins(cfg)
        contract = binding(args, source, args.slot)
        engine.authenticate_loaded(cfg, model, tok, actual, registry[contract["model_key"]])
        require([tok.encode(candidate, add_special_tokens=False) for candidate in (" A", " B", " C", " D")]
                == [[token] for token in ANSWER_IDS], "TimeDial serving tokenizer not exact")
        reader = four_choice_reader(stock)(model, stack, tok, torch, adapters.mixed_precision, ANSWER_IDS, base)
        memory = lambda: engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        admission = write(out / "admission.json", {**contract, **admit(reader, stock, source, start, memory)})
        wire, _ = doc(args.blind / "blind-wire.json", 64 * 1024 * 1024, source["wire_sha256"])
        lanes(wire)
        special_tokens = set(tok.all_special_ids)
        require(all(row["tokens"][0] == tok.bos_token_id and
                    all(token not in special_tokens for token in row["tokens"][1:]) for row in wire), "TimeDial BOS position changed")
        answers, timed = inference(reader, stock, wire, source, start, memory)
        stock.guard(start, memory)
        prediction = write(out / "predictions.json", {**contract, "logits": answers, "timing": timed,
                           "admission_sha256": admission, "adapter_sha256": actual["adapter_sha256"],
                           "frozen_model_sha256": digest(actual["model_fingerprints"].encode()),
                           "registry_sha256": REGISTRY_PIN, "memory": memory(),
                           "application_s": monotonic() - start})
        terminal = write(out / "terminal.json", {**contract, "predictions_sha256": prediction,
                         "admission_sha256": admission, "native_key_accessed": False,
                         "status": "complete", "rows": len(answers)})
        print(terminal)
    finally:
        stack.close()


if __name__ == "__main__":
    from importlib import import_module
    import sys
    root = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    for name in ("blind", "results", "model", "e361", "e350", "e346", "e334", "e314"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "receipt-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--slot", type=int, required=True)
    args = parser.parse_args()
    parent = args.e361.resolve()
    manifest = parent / "E361_COMPUTE.sha256"
    require(digest(manifest.read_bytes()) == E361_SOURCE, "DREAM parent manifest changed")
    for line in manifest.read_text().splitlines():
        pin, filename = line.split(maxsplit=1)
        child = parent / filename
        require(child.resolve().parent == parent and not child.is_symlink() and digest(child.read_bytes()) == pin,
                "DREAM inherited module changed")
    sys.path.insert(0, str(parent))
    inherited = import_module("common_e361")
    require(Path(inherited.__file__).resolve() == parent / "common_e361.py", "DREAM ABI import shadowed")
    _, stock, base = inherited.inherit(args)
    run(args, stock, base)
