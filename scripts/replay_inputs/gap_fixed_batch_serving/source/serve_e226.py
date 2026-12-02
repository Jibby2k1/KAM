"""Inference-only evaluation of prespecified GAP serving layouts."""
from argparse import ArgumentParser
from collections import defaultdict
from math import ceil
from pathlib import Path
from time import monotonic, monotonic_ns


from common import checked, digest, key, require, write
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from prepare_assignment import ROLE_SOURCE_PIN
from reader import canary, label_columns, prepare_batch, synthetic
from release_e209 import add_release, design, gate, release_args, verify_receipt
from score_e209 import authenticate_wire
from serving_geometry import decisions, group_items, materialize_rows, work_units

LIMITS = {"application_s": 720, "peak_bytes": 40 * 1024**3,
          "max_projected_s": 660, "closure_s": 25, "projection_headroom": 1.35}
MODES = ("single", "mirrored")
REQUEST_COUNTS = (1, 8)
REPEATS = 3


def measured(decoder, pad, labels, unit, width, orders, mode, offset, events):
    torch = decoder.torch
    torch.cuda.synchronize()
    start = monotonic_ns()
    rows = materialize_rows(unit, orders, mode)
    batch = prepare_batch(torch, rows, width, pad, "cuda", labels)
    before, after = events
    before.record()
    logits = label_columns(decoder, batch, labels, "full")
    after.record()
    prediction = decisions(unit, orders, mode, logits.cpu().tolist(), offset)
    torch.cuda.synchronize()
    seconds = (monotonic_ns() - start) / 1e9
    prefill = before.elapsed_time(after) / 1000
    require(seconds > 0 and prefill > 0, "nonpositive timing")
    return prediction, seconds, prefill


def generated_unit(width, count):
    rows = synthetic(2 * count, width, 726857 + width + count)
    grouped = []
    for i in range(count):
        pair = tuple({**rows[2 * i + view], "id": i, "view": view} for view in (0, 1))
        grouped.append((i, pair))
    return grouped


def generated_qualification(decoder, pad, labels, widths, totals, started):
    torch = decoder.torch
    admitted = {}
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    for count in REQUEST_COUNTS:
        for width in widths:
            unit = generated_unit(width, count)
            orders = [i % 2 for i in range(count)]
            times = {}
            for mode in MODES:
                results = []
                for _ in range(4):
                    guard(started, LIMITS)
                    results.append(measured(decoder, pad, labels, unit, width, orders, mode, 0.3, events))
                require(all(result[0] == results[0][0] for result in results), "generated same-shape raw receipt changed")
                times[mode] = max(r[1] for r in results[1:])
            admitted[f"{count}-{width}"] = times
    projection = monotonic() - started + LIMITS["closure_s"]
    for count in REQUEST_COUNTS:
        groups = ceil(totals / count) + len(widths) - 1
        worst = sum(max(admitted[f"{count}-{width}"][m] for width in widths) for m in MODES)
        # The warm pass uses one safe generated request per actually seen shape.
        projection += LIMITS["projection_headroom"] * (REPEATS * groups + count * len(widths)) * worst
    return {"projection_seconds": projection, "memory": peaks(torch),
            "worst_warm_event_seconds": admitted, "strict_repeat_parity": True,
            "go": projection <= LIMITS["max_projected_s"]
                  and max(peaks(torch).values()) <= LIMITS["peak_bytes"]}


def read_assignments(path, pin, source):
    wire = checked(path, pin)
    require(set(wire) == {"study", "role", "e209_source", "e209_wire", "e209_blind_source",
                          "rows", "orders", "label_or_text_fields"}
            and wire["study"] == "kam-e226-gap-serving-latency-v1" and wire["role"] == "held"
            and wire["e209_source"] == ROLE_SOURCE_PIN and wire["rows"] == source["rows"]
            and wire["e209_wire"] == source["reader_wire_sha256"]
            and wire["e209_blind_source"] == source["qualified_blind_source_sha256"]
            and wire["label_or_text_fields"] is False and len(wire["orders"]) == source["rows"]
            and all(type(i) is int and i in (0, 1) for i in wire["orders"])
            and wire["orders"].count(0) == wire["orders"].count(1) == 192,
            "prespecified neutral order vector differs")
    return wire["orders"]


def serving_observations(decoder, pad, labels, groups, orders, offset, started):
    torch = decoder.torch
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    out = {}
    for count in REQUEST_COUNTS:
        work = work_units(groups, count)
        # Warm every actually instantiated physical batch shape using generated inputs.
        for width, size in sorted({(width, len(unit)) for width, unit in work}):
            guard(started, LIMITS)
            warm = generated_unit(width, size)
            for mode in MODES:
                measured(decoder, pad, labels, warm, width, [0] * len(warm), mode, offset, events)
        timings = defaultdict(list)
        original = {}
        for repeat in range(REPEATS):
            for rank, (width, unit) in enumerate(work):
                guard(started, LIMITS)
                sequence = MODES if (rank + repeat) % 2 == 0 else MODES[::-1]
                for mode in sequence:
                    z, host, prefill = measured(decoder, pad, labels, unit, width, orders, mode, offset, events)
                    index = (rank, mode)
                    if repeat == 0:
                        original[index] = z
                    require(original[index] == z, "native repeated same-shape logits or choices changed")
                    timings[index].append({"host_s": host, "prefill_s": prefill})
                require(max(peaks(torch).values()) <= LIMITS["peak_bytes"], "live allocation limit missed")
        incremental = {}
        for mode in MODES:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            for width, size in sorted({(width, len(unit)) for width, unit in work}):
                guard(started, LIMITS)
                sample = generated_unit(width, size)
                measured(decoder, pad, labels, sample, width, [0] * size, mode, offset, events)
            incremental[mode] = torch.cuda.max_memory_allocated() - base
        out[str(count)] = {
            "work_units": [{
                "width": w, "items": len(unit),
                "paths": {mode: {"timing": timings[i, mode], "predictions": original[i, mode]} for mode in MODES},
            } for i, (w, unit) in enumerate(work)],
            "separate_generated_incremental_bytes": incremental,
        }
    return out


def main():
    import torch
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "wire", "assignments", "model-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--assignment-sha", required=True)
    parser.add_argument("--checkpoint", type=int, choices=range(7), required=True)
    add_release(parser)
    args = parser.parse_args()
    args.role = "held"
    args.output.mkdir(mode=0o700)
    terminal = args.output / "terminal.json"
    start = monotonic()
    study = "kam-e226-gap-serving-latency-v1"
    cfg, lock, roster = design()
    src = verify_receipt(args.source, ROLE_SOURCE_PIN, "held", cfg, lock)
    release_args(args, lock, src)
    offsets, _ = gate(args.offset_file, args.offset_pin, args.dev_decision, args.dev_pin, lock)
    registered = cfg["checkpoints"][args.checkpoint]
    tag = key(registered)
    rt = runtime(torch, args.model_root, cfg, cfg)
    step = "generated"
    try:
        decoder, pad, meta, load = model_setup(args.model_root, registered, cfg, roster)
        labels = src["label_ids"]
        before_source = canary(decoder, pad, labels, cfg)
        admit = generated_qualification(decoder, pad, labels, sorted(map(int, src["width_buckets"])),
                                         src["rows"], start)
        admit_sha = write(args.output / "generated-admission.json", {
            **admit, "study": study, "tag": tag, "generated_original_canary": before_source,
            "wire_opened": False, "source_receipt_sha256": ROLE_SOURCE_PIN, "load_seconds": load,
        }, sync=True)
        if not admit["go"]:
            raise Budget("generated admission did not pass")
        step = "held-blind"
        orders = read_assignments(args.assignments, args.assignment_sha, src)
        groups = group_items(authenticate_wire(args.wire, src, cfg, lock), src["rows"])
        results = serving_observations(decoder, pad, labels, groups, orders, offsets["offsets"][tag], start)
        decoder.stack.close()
        del decoder
        clear(torch)
        guard(start, LIMITS)
        sealed = write(args.output / "private-frozen-batched-scores.json", {
            "study": study, "tag": tag, "adapter_sha256": meta["adapter_sha256"], "role": "held",
            "source_receipt_sha256": ROLE_SOURCE_PIN, "assignment_sha256": args.assignment_sha,
            "offset_sha256": args.offset_pin, "admission_sha256": admit_sha,
            "repeats": REPEATS, "batches": results, "runtime": rt,
        }, sync=True)
        write(terminal, {"study": study, "tag": tag, "status": "sealed-complete",
                         "private_receipt_sha256": sealed, "elapsed_seconds": monotonic() - start,
                         "source_labels_seen": False}, sync=True)
    except (Budget, ValueError, RuntimeError, OSError):
        if not terminal.exists():
            write(terminal, {"study": study, "tag": tag, "status": f"{step}-stop",
                             "source_labels_seen": False}, sync=True)
        raise


if __name__ == "__main__":
    main()
