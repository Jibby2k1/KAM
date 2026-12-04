"""Run the amended ROPES contrast evaluation with physical batches of eight only."""

from argparse import ArgumentParser
import math
import os
from pathlib import Path
import sys
from time import monotonic

import run_standard_contrast as v1


e314 = v1.e314
AMENDMENT = "db14702d937b600e7702c9bfd6e151494e90393a1d5371bfc7f3851ac708f83e"
PHYSICAL_BATCHES = v1.FULL_BATCHES + 1


class DuplicateTailMismatch(ValueError):
    """A native tail example changed across its two physical positions."""


class RepeatedBatchMismatch(ValueError):
    """An exact native physical-batch repeat changed its output."""


def identity(source_pin, key):
    return v1.identity(source_pin, key) | {"batch_amendment_sha256": AMENDMENT}


def duplicate_tail(rows):
    e314.require(len(rows) == v1.TAIL, "expected exactly four logical tail inputs")
    return [*rows, *rows]


def duplicates_agree(outputs):
    return len(outputs) == v1.BATCH and outputs[:v1.TAIL] == outputs[v1.TAIL:]


def generated_parity(decode, rows):
    e314.require(len(rows) == v1.BATCH and len(set(map(len, rows))) >= 3,
                 "the generated reference needs eight heterogeneous inputs")
    reference, repeated = decode(rows), decode(rows)
    singletons = [decode([row])[0] for row in rows]
    tail = duplicate_tail(rows[-v1.TAIL:])
    duplicated, duplicated_repeat = decode(tail), decode(tail)
    return {
        "generated_b8_repeat_parity": reference == repeated,
        "generated_b8_singleton_parity": reference == singletons,
        "generated_tail_b8_duplicate_parity": duplicates_agree(duplicated) and duplicates_agree(duplicated_repeat),
        "generated_tail_b8_reference_parity": duplicated[:v1.TAIL] == reference[-v1.TAIL:],
        "generated_tail_b8_singleton_parity": duplicated[:v1.TAIL] == singletons[-v1.TAIL:],
        "generated_tail_b8_repeat_parity": duplicated == duplicated_repeat,
    }


def forecast(times, elapsed, runtime):
    return elapsed + runtime["projection_slack"] * (PHYSICAL_BATCHES + 2) * max(times) + runtime["closeout_seconds"]


def preflight(cfg, source, receipt, torch, model, tokenizer, stack, decode, cache_check, start, load_s, eos):
    cache = cache_check(model, stack, tokenizer)
    rows = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": v1.prompt_parts(*item)}], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False) for item in v1.FIXTURE]
    parity = generated_parity(
        lambda inputs: v1.generated(decode, torch, model, stack, tokenizer, inputs, v1.STEPS)[0], rows,
    )
    maximum = source["geometry"]["max_native_prompt_tokens"]
    sample = tokenizer.encode(" Green", add_special_tokens=False)[-1]
    forced = [[sample] * maximum for _ in range(v1.BATCH)]
    samples = [
        v1.generated(decode, torch, model, stack, tokenizer, forced, v1.STEPS, force=True)[1]
        for _ in range(3)
    ]
    times = samples[1:]
    runtime = cfg["runtime"]
    projection = forecast(times, monotonic() - start, runtime)
    measured = v1.memory(torch)
    go = (all(parity.values()) and v1.cache_admitted(cache)
          and all(math.isfinite(t) and t > 0. for t in times)
          and math.isfinite(projection) and 0. < projection <= v1.CAP_PROJECTED
          and all(0 < v <= runtime["max_cuda_bytes"] for v in measured.values()))
    return receipt | parity | {
        "actual_cache_parity": cache, "native_wire_opened_before_admission": False,
        "native_geometry": source["geometry"], "physical_batch_size": v1.BATCH, "physical_batches": PHYSICAL_BATCHES,
        "forced_physical_width": maximum, "warmed_forced_64_batch_s": {"b8": times},
        "load_wall_s": load_s, "projection_s": projection, "memory": measured,
        "go": go, "effective_eos_ids": eos,
    }


def evaluate_wire(wire, groups, decode, check_limits):
    e314.require(len(groups) == PHYSICAL_BATCHES and all(len(group) == v1.BATCH for group in groups[:-1])
                 and len(groups[-1]) == v1.TAIL, "logical contrast batch roster changed")
    predictions = {}
    times = []
    for index, group in enumerate(groups):
        tail = index == PHYSICAL_BATCHES - 1
        rows = [wire[i]["tokens"] for i in group]
        if tail:
            rows = duplicate_tail(rows)
        check_limits()
        outputs, elapsed = decode(rows)
        e314.require(len(outputs) == v1.BATCH and math.isfinite(elapsed) and elapsed > 0.,
                     "an amended physical B8 output changed shape or timing")
        times.append(elapsed)
        if tail and not duplicates_agree(outputs):
            raise DuplicateTailMismatch("the first native tail B8 had unequal duplicate copies")
        if index == 0 or tail:
            check_limits()
            repeated, _ = decode(rows)
            if tail and not duplicates_agree(repeated):
                raise DuplicateTailMismatch("the repeated native tail B8 had unequal duplicate copies")
            if repeated != outputs:
                raise RepeatedBatchMismatch("an exact repeated first or tail native B8 changed")
        for ordinal, (text, ids, stop) in zip(group, outputs[:len(group)], strict=True):
            e314.require(ordinal not in predictions, "duplicate scored ordinal despite logical roster")
            predictions[ordinal] = {"ordinal": ordinal, "completion": text, "stop": stop, "generated_tokens": len(ids)}
    check_limits()
    e314.require(set(predictions) == set(range(v1.ROWS)) and len(times) == PHYSICAL_BATCHES,
                 "incomplete amended predictions or physical batch count")
    return [predictions[i] for i in range(v1.ROWS)], times


def run(args, cfg, target, key, assignment, start):
    import torch

    sys.path.insert(0, str(e314.HERE / "engine"))
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT, cache_check, generate

    e314.require((CONTEXT, cfg["context"], cfg["batch"], cfg["max_new_tokens"]) == (4096, 4096, v1.BATCH, v1.STEPS),
                 "frozen E314 context or batch changed")
    v1.require_runtime(cfg, torch)
    e314.validate_tok(args.model_root / "model", cfg)
    v1.validate_inference(args.inference)
    source = v1.verify_source(args.inference / "source-receipt.json", args.source_pin, CONTEXT - v1.STEPS)
    receipt = identity(args.source_pin, key)
    chosen = e314.pins(cfg)[key]
    load_start = monotonic()
    model, tokenizer, stack, meta = load_checkpoint(args.model_root, *assignment)
    torch.cuda.synchronize()
    try:
        eos = v1.authenticate_loaded(cfg, model, tokenizer, meta, chosen)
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
        groups = v1.validate_wire(wire, source, cfg["context"], len(tokenizer))

        def limits():
            e314.require(monotonic() - start <= v1.CAP_APPLICATION
                         and max(v1.memory(torch).values()) <= cfg["runtime"]["max_cuda_bytes"],
                         "native contrast time or memory gate stopped")

        rows, times = evaluate_wire(
            wire, groups, lambda inputs: v1.generated(generate, torch, model, stack, tokenizer, inputs, v1.STEPS),
            limits,
        )
        output = receipt | {
            "blind_wire_sha256": source["blind_wire_sha256"], "adapter_sha256": meta["adapter_sha256"],
            "timing_admission_sha256": timing_pin, "gpu": cfg["runtime"]["gpu"], "eos_ids": eos,
            "native_batch_seconds": times, "first_native_batch_repeated_exactly": True,
            "tail_native_batch_repeated_exactly": True, "tail_native_duplicates_exact": True,
            "application_s": monotonic() - start, "memory": v1.memory(torch), "rows": rows,
        }
    finally:
        stack.close()

    out = e314.write(target / "predictions.json", output)
    e314.write(target / "terminal.json", receipt | {
        "status": "complete", "output_sha256": out, "rows": len(rows),
        "timing_admission_sha256": timing_pin, "gold_accessed": False,
    })
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("work", "inference", "model-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source-pin", required=True)
    parser.add_argument("--slot", required=True, type=int)
    args = parser.parse_args()
    start = monotonic()
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    e314.check(here / "STANDARD_EVALUATION.md", v1.PROTOCOL)
    e314.check(here / "BATCH_AMENDMENT.md", AMENDMENT)
    cfg = e314.plan()
    assignments = e314.assignments(cfg)
    e314.require(0 <= args.slot < len(assignments) and os.environ.get("SLURM_ARRAY_TASK_ID") in (None, str(args.slot)),
                 "invalid scheduled checkpoint slot")
    v1.owned(args.work, directory=True)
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
