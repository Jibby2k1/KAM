"""Run one frozen E314 reader on the blinded full ROPES contrast wire."""

from argparse import ArgumentParser
from collections import Counter
import math
import os
from pathlib import Path
import stat
import sys
from time import monotonic

import common_e314 as e314
from materialize_e314 import prompt_parts
from runner_e314 import authenticate_loaded, generated, memory, require_runtime


STUDY = "kam-ropes-author-contrast-standard-v1"
PROTOCOL = "d504dd2898d18707935b3196c992be3e772604f6b538aa9f2a38f4f5392f225e"
SOURCE_CENSUS = "2c51b5f9d4320c7f8b3d0776b7f3c3166f88fed6d1fdd888a89e19ef82397a4b"
MEMBERS = {
    "original": "a4d4cc6fec141925c858b5274e2d5d35ae43970c130f1ce008da1bec16b8ddad",
    "edit": "6c814fe87869b0d36f8b5d2d674ceefe89fa369fc483d6ba769975e235e431ca",
}
PAIRS, COMPONENTS = 974, 97
ROWS, FULL_BATCHES, BATCH, TAIL = 2 * PAIRS, 243, 8, 4
GEOMETRY_COUNTS = {"rows": ROWS, "batches": FULL_BATCHES + 1, "full_batches": FULL_BATCHES,
                   "tail_batch_size": TAIL}
WIDTH_FIELDS = {"min_native_prompt_tokens", "max_native_prompt_tokens", "physical_batch_width_histogram"}
CAP_PROJECTED, CAP_APPLICATION = 1200, 1420
STEPS = 64
FIXTURE = (
    ("A jar holds used stamps.", "A box holds unused stamps.", "Which container holds used stamps?"),
    ("A green sign labels the nearest gate.", "The visitor follows the green sign.", "What color was the sign?"),
    ("A basket has four apples.", "Mia eats one apple.", "How many apples remain?"),
    ("A light switch can be off or on.", "A child turns the switch on.", "Which setting did the child choose?"),
    ("The station has an upper deck and a lower deck.", "A passenger walks to the upper deck.", "Where did the passenger go?"),
    ("A bowl is on the table.", "Ivy lifts the bowl.", "What object does Ivy lift?"),
    ("A player can score red or blue points.", "The displayed marker is blue.", "Which color is displayed?"),
    ("A road marker has the name of a local village.", "The sign reads Beckford.", "What village is named?"),
)


def identity(source_pin, key):
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "e314_lock_sha256": e314.LOCK,
            "source_receipt_sha256": source_pin, "model_key": key}


def source_lineage():
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "e314_lock_sha256": e314.LOCK,
            "source_census_sha256": SOURCE_CENSUS, "pairs": PAIRS, "paired_components": COMPONENTS,
            "author_members_sha256": MEMBERS}


def owned(path, *, directory=False):
    metadata = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    e314.require(expected(metadata.st_mode) and metadata.st_uid == os.geteuid() and not metadata.st_mode & 0o077,
                 "expected a real owner-only role path")


def validate_inference(path):
    owned(path, directory=True)
    e314.require({item.name for item in path.iterdir()} == {"source-receipt.json", "blind-wire.json"},
                 "inference must contain only its two authorized blind-role inputs")
    for name in ("source-receipt.json", "blind-wire.json"):
        owned(path / name)


def validate_geometry(geometry, cap):
    e314.require(type(geometry) is dict and set(geometry) == set(GEOMETRY_COUNTS) | WIDTH_FIELDS
                 and all(type(geometry[k]) is int and geometry[k] == v for k, v in GEOMETRY_COUNTS.items()),
                 "wrong frozen contrast batch denominator")
    minimum, maximum = (geometry[name] for name in ("min_native_prompt_tokens", "max_native_prompt_tokens"))
    hist = geometry["physical_batch_width_histogram"]
    e314.require(type(minimum) is type(maximum) is int and 0 < minimum <= maximum <= cap
                 and type(hist) is list and len(hist) >= 2, "invalid contrast prompt width range")
    e314.require(all(type(row) is list and len(row) == 3
                     and all(type(x) is int for x in row) and row[0] in (TAIL, BATCH)
                     and minimum <= row[1] <= maximum and row[2] > 0 for row in hist),
                 "invalid contrast physical width histogram")
    keys = [(size, width) for size, width, _ in hist]
    e314.require(keys == sorted(set(keys)) and hist[0] == [TAIL, maximum, 1]
                 and all(row[0] == BATCH for row in hist[1:])
                 and sum(row[2] for row in hist[1:]) == FULL_BATCHES,
                 "physical histogram must bind every B8 and the single widest B4")


def verify_source(path, pin, cap):
    e314.check(path, pin)
    source = e314.read(path)
    expected = source_lineage()
    e314.require(type(source) is dict and set(source) == set(expected) | {"blind_wire_sha256", "gold_sha256", "geometry"}
                 and all(type(source[k]) is type(value) and source[k] == value for k, value in expected.items())
                 and all(type(source[k]) is str and e314.HEX.fullmatch(source[k])
                         for k in ("blind_wire_sha256", "gold_sha256")),
                 "unexpected source or publisher authority")
    validate_geometry(source["geometry"], cap)
    return source


def layout(widths):
    e314.require(len(widths) == ROWS and all(type(width) is int and width > 0 for width in widths),
                 "a complete positive-width native wire is required")
    order = sorted(range(ROWS), key=lambda i: (widths[i], i))
    groups = [order[begin:begin+BATCH] for begin in range(0, ROWS, BATCH)]
    counts = Counter((len(group), max(widths[i] for i in group)) for group in groups)
    geometry = GEOMETRY_COUNTS | {
        "min_native_prompt_tokens": min(widths), "max_native_prompt_tokens": max(widths),
        "physical_batch_width_histogram": [[size, width, count] for (size, width), count in sorted(counts.items())],
    }
    return groups, geometry


def validate_wire(wire, source, context, vocab):
    cap = context - STEPS
    e314.require(type(wire) is list and len(wire) == ROWS, "incomplete native contrast wire")
    for i, row in enumerate(wire):
        e314.require(type(row) is dict and set(row) == {"ordinal", "tokens"} and type(row["ordinal"]) is int
                     and row["ordinal"] == i and type(row["tokens"]) is list and 0 < len(row["tokens"]) <= cap
                     and all(type(token) is int and 0 <= token < vocab for token in row["tokens"]),
                     "invalid blind contrast ordinal or token sequence")
    groups, geometry = layout([len(row["tokens"]) for row in wire])
    e314.require(geometry == source["geometry"], "contrast token widths differ from the sealed geometry")
    return groups


def generated_parity(decode, rows):
    """Compare exact text, token words and stop classes independently."""
    e314.require(len(rows) == BATCH and len(set(map(len, rows))) >= 3, "need heterogeneous generated B8 positions")
    first_b8, b8_repeat = decode(rows), decode(rows)
    b4_left, b4_right = rows[:TAIL], rows[TAIL:]
    first_b4 = decode(b4_left) + decode(b4_right)
    b4_repeat = decode(b4_left) + decode(b4_right)
    singletons = [decode([row])[0] for row in rows]
    return {"generated_b8_repeat_parity": first_b8 == b8_repeat,
            "generated_b4_repeat_parity": first_b4 == b4_repeat,
            "generated_b8_singleton_parity": first_b8 == singletons,
            "generated_b4_singleton_parity": first_b4 == singletons,
            "generated_b8_b4_parity": first_b8 == first_b4}


def cache_admitted(cache):
    return (type(cache) is dict and set(cache) == {"same_argmax", "cases", "mean_abs", "max_abs"}
            and type(cache["same_argmax"]) is type(cache["cases"]) is int
            and cache["same_argmax"] == cache["cases"] == 2
            and all(type(cache[k]) is float and math.isfinite(cache[k]) for k in ("mean_abs", "max_abs"))
            and 0. <= cache["mean_abs"] < .2 and cache["max_abs"] >= cache["mean_abs"])


def forecast(times, elapsed, runtime):
    return (elapsed + runtime["projection_slack"] * ((FULL_BATCHES + 1) * max(times["b8"]) + 2 * max(times["b4"]))
            + runtime["closeout_seconds"])


def preflight(cfg, source, receipt, torch, model, tokenizer, stack, decode, cache_check, start, load_s, eos):
    cache = cache_check(model, stack, tokenizer)
    rows = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_parts(*item)}], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False) for item in FIXTURE]
    parity = generated_parity(lambda rows: generated(decode, torch, model, stack, tokenizer, rows, STEPS)[0], rows)
    maximum = source["geometry"]["max_native_prompt_tokens"]
    sample = tokenizer.encode(" Green", add_special_tokens=False)[-1]
    times = {}
    for name, size in (("b8", BATCH), ("b4", TAIL)):
        forced = [[sample] * maximum for _ in range(size)]
        samples = [generated(decode, torch, model, stack, tokenizer, forced, STEPS, force=True)[1] for _ in range(3)]
        times[name] = samples[1:]
    runtime = cfg["runtime"]
    projection = forecast(times, monotonic() - start, runtime)
    measured = memory(torch)
    go = (all(parity.values()) and cache_admitted(cache)
          and all(math.isfinite(t) and t > 0. for durations in times.values() for t in durations)
          and math.isfinite(projection) and 0. < projection <= CAP_PROJECTED
          and all(0 < v <= runtime["max_cuda_bytes"] for v in measured.values()))
    return receipt | parity | {
        "actual_cache_parity": cache, "native_wire_opened_before_admission": False,
        "native_geometry": source["geometry"], "forced_physical_width": maximum, "warmed_forced_64_batch_s": times,
        "load_wall_s": load_s, "projection_s": projection, "memory": measured, "go": go, "effective_eos_ids": eos,
    }


def evaluate_wire(wire, groups, decode, check_limits):
    predictions = {}
    durations = []
    for index, group in enumerate(groups):
        check_limits()
        rows = [wire[i]["tokens"] for i in group]
        result, elapsed = decode(rows)
        e314.require(len(result) == len(rows) and math.isfinite(elapsed) and elapsed > 0, "native batch output changed")
        durations.append(elapsed)
        if index in (0, len(groups) - 1):
            check_limits()
            repeated, _ = decode(rows)
            e314.require(repeated == result, "exact repeated first B8 or tail B4 changed")
        for ordinal, (text, ids, stop) in zip(group, result, strict=True):
            e314.require(ordinal not in predictions, "duplicate prediction ordinal")
            predictions[ordinal] = {"ordinal": ordinal, "completion": text, "stop": stop, "generated_tokens": len(ids)}
    check_limits()
    e314.require(set(predictions) == set(range(ROWS)) and len(durations) == FULL_BATCHES + 1,
                 "incomplete native predictions")
    return [predictions[i] for i in range(ROWS)], durations


def run(args, cfg, target, key, assignment, start):
    import torch

    sys.path.insert(0, str(e314.HERE / "engine"))
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT, cache_check, generate

    e314.require((CONTEXT, cfg["context"], cfg["batch"], cfg["max_new_tokens"]) == (4096, 4096, BATCH, STEPS),
                 "frozen E314 context or batch changed")
    require_runtime(cfg, torch)
    e314.validate_tok(args.model_root / "model", cfg)
    validate_inference(args.inference)
    source = verify_source(args.inference / "source-receipt.json", args.source_pin, CONTEXT - STEPS)
    receipt = identity(args.source_pin, key)
    chosen = e314.pins(cfg)[key]
    load_start = monotonic()
    model, tokenizer, stack, meta = load_checkpoint(args.model_root, *assignment)
    torch.cuda.synchronize()
    try:
        eos = authenticate_loaded(cfg, model, tokenizer, meta, chosen)
        torch.cuda.reset_peak_memory_stats()
        admission = preflight(cfg, source, receipt, torch, model, tokenizer, stack, generate, cache_check,
                              start, monotonic() - load_start, eos)
        timing_pin = e314.write(target / "timing-admission.json", admission)
        if not admission["go"]:
            e314.write(target / "terminal.json", receipt | {
                "status": "generated-admission-stop", "timing_admission_sha256": timing_pin,
                "native_wire_opened": False, "gold_accessed": False,
            })
            return False
        path = args.inference / "blind-wire.json"
        e314.check(path, source["blind_wire_sha256"])
        wire = e314.read(path)
        groups = validate_wire(wire, source, cfg["context"], len(tokenizer))

        def limits():
            e314.require(monotonic() - start <= CAP_APPLICATION
                         and max(memory(torch).values()) <= cfg["runtime"]["max_cuda_bytes"],
                         "native contrast time or memory gate stopped")

        rows, times = evaluate_wire(
            wire, groups, lambda rows: generated(generate, torch, model, stack, tokenizer, rows, STEPS), limits,
        )
        out = e314.write(target / "predictions.json", receipt | {
            "blind_wire_sha256": source["blind_wire_sha256"], "adapter_sha256": meta["adapter_sha256"],
            "timing_admission_sha256": timing_pin, "gpu": cfg["runtime"]["gpu"], "eos_ids": eos,
            "native_batch_seconds": times, "first_native_batch_repeated_exactly": True,
            "tail_native_batch_repeated_exactly": True, "application_s": monotonic() - start,
            "memory": memory(torch), "rows": rows,
        })
        e314.write(target / "terminal.json", receipt | {
            "status": "complete", "output_sha256": out, "rows": len(rows),
            "timing_admission_sha256": timing_pin, "gold_accessed": False,
        })
        return True
    finally:
        stack.close()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("work", "inference", "model-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source-pin", required=True)
    parser.add_argument("--slot", required=True, type=int)
    args = parser.parse_args()
    start = monotonic()
    os.umask(0o077)
    e314.check(Path(__file__).with_name("STANDARD_EVALUATION.md"), PROTOCOL)
    cfg = e314.plan()
    assignments = e314.assignments(cfg)
    e314.require(0 <= args.slot < len(assignments) and os.environ.get("SLURM_ARRAY_TASK_ID") in (None, str(args.slot)),
                 "invalid scheduled checkpoint slot")
    owned(args.work, directory=True)
    assignment = assignments[args.slot]
    key = e314.model_key(assignment)
    target = args.work / key
    target.mkdir(mode=0o700)
    try:
        complete = run(args, cfg, target, key, assignment, start)
    except (ValueError, RuntimeError, AssertionError, KeyError, TypeError, OSError) as issue:
        terminal = target / "terminal.json"
        if not terminal.exists():
            e314.write(terminal, identity(args.source_pin, key) | {
                "status": "reader-stop", "error_class": type(issue).__name__, "gold_accessed": False,
            })
        raise SystemExit(2) from issue
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
