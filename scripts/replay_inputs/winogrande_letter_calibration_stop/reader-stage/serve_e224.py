"""Read only one gated E224 source role and seal its two-letter logits."""

from argparse import ArgumentParser
from math import ceil
import os
from pathlib import Path
from time import monotonic

import numpy as np

from common import key, require, write
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from reader import canary, synthetic
from release_e224 import ROLES, checked_role, design, pins, release, release_cli
from score_e209 import authenticate_wire, measured


def shape_batches(receipt, cfg):
    require(cfg["batch"] == 8, "frozen B8 score plan changed")
    return {int(w): ceil(n / cfg["batch"]) for w, n in receipt["width_buckets"].items()}


def raw_columns_equal(a, b):
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    return x.shape == y.shape and np.array_equal(x.view(np.uint32), y.view(np.uint32))


def preflight(a, torch, receipt, cfg, lock, models, start):
    shape = shape_batches(receipt, cfg)
    limits = lock["limits"]
    rows_by_width = {width: synthetic(cfg["batch"], width, lock["generated_shape_seed"] + width)
                     for width in sorted(shape)}
    history = {}
    for item in cfg["checkpoints"]:
        guard(start, limits)
        dec, pad, _, loading = model_setup(a.model_root, item, cfg, models)
        checks = canary(dec, pad, receipt["label_ids"], cfg)
        times = {}
        for width, generated in rows_by_width.items():
            sample = []
            for i in range(1 + limits["repeated_shapes"]):
                guard(start, limits)
                _, elapsed = measured(dec, generated, width, pad, receipt["label_ids"])
                if i > 0:
                    sample.append(elapsed)
            times[str(width)] = sample
        memory = peaks(torch)
        dec.stack.close()
        del dec
        unloading = clear(torch)
        history[key(item)] = {"generated_e191_canary": checks, "warmed_full_times_s": times, "peak": memory,
                              "load_seconds": loading, "unload_seconds": unloading}
    model_work = 0.0
    for record in history.values():
        model_work += record["load_seconds"] + record["unload_seconds"]
        for width, count in shape.items():
            projected_batches = count + lock["native_repeat_first_batch_per_width"]
            model_work += projected_batches * max(record["warmed_full_times_s"][str(width)])
    projected = monotonic() - start + limits["headroom"] * model_work + limits["closure_s"]
    memory = max(max(x["peak"].values()) for x in history.values())
    go = 0 < projected <= limits["max_projected_s"] and 0 < memory <= limits["allocator_cap_bytes"]
    return {"study": lock["study"], "role": a.role, "go": go, "wire_opened": False,
            "source_pin": a.source_pin, "all_in_projected_seconds": projected, "peak_bytes": memory,
            "estimated_main_work_seconds_before_headroom": model_work,
            "shape_body_batches_before_fixed_width_repeats": shape,
            "checkpoints": history}


def native(a, torch, bins, cfg, lock, models, receipt, start):
    limits = lock["limits"]
    expected_ids = [(i, v) for i in range(receipt["rows"]) for v in (0, 1)]
    all_scores = {}
    for item in cfg["checkpoints"]:
        guard(start, limits)
        tag = key(item)
        dec, pad, meta, loading = model_setup(a.model_root, item, cfg, models)
        values = []
        timing = {}
        for width, prompts in sorted(bins.items()):
            durations = []
            repeat_durations = []
            for i in range(0, len(prompts), cfg["batch"]):
                guard(start, limits)
                part = prompts[i:i + cfg["batch"]]
                columns, secs = measured(dec, part, width, pad, receipt["label_ids"])
                durations.append(secs)
                if i == 0:
                    for _ in range(lock["native_repeat_first_batch_per_width"]):
                        guard(start, limits)
                        again, repeated_seconds = measured(dec, part, width, pad, receipt["label_ids"])
                        require(raw_columns_equal(columns, again), "matched real B8 repeat changed raw float columns")
                        repeat_durations.append(repeated_seconds)
                values.extend({"id": q["id"], "view": q["view"], "label_logits": col}
                              for q, col in zip(part, columns, strict=True))
                require(max(peaks(torch).values()) <= limits["allocator_cap_bytes"], "native score allocation cap exceeded")
            timing[str(width)] = {"batches": len(durations), "total_s": sum(durations), "max_s": max(durations),
                                  "repeat_bitwise_equal": True, "repeat_batch_times_s": repeat_durations}
        values.sort(key=lambda r: (r["id"], r["view"]))
        require([(q["id"], q["view"]) for q in values] == expected_ids, "native checkpoint output incomplete")
        all_scores[tag] = write(a.output / f"private-{tag}.json",
                                {"study": lock["study"], "role": a.role, "tag": tag,
                                 "score_source_pin": a.source_pin, "reader_wire_sha256": receipt["reader_wire_sha256"],
                                 "adapter_sha256": meta["adapter_sha256"], "by_view": values,
                                 "model_load_s": loading, "peak": peaks(torch), "timing": timing}, sync=True)
        dec.stack.close()
        del dec
        clear(torch)
    return all_scores


def main(a):
    import torch
    start = monotonic()
    cfg, lock, models, qualification = design()
    receipt = checked_role(a, cfg, lock, qualification)
    release(a, lock, models, receipt)
    a.output.mkdir(mode=0o700)
    terminal = a.output / "terminal.json"
    phase = "generated"
    try:
        rt = runtime(torch, a.model_root, cfg, cfg)
        admission = preflight(a, torch, receipt, cfg, lock, models, start)
        admitted = write(a.output / "generated-admission.json", admission, sync=True)
        if not admission["go"]:
            write(terminal, {"study": lock["study"], "role": a.role, "status": "timing-or-memory-stop",
                             "admission_sha256": admitted, "wire_opened": False}, sync=True)
            return 2
        phase = "native"
        groups = authenticate_wire(a.wire, receipt, cfg, lock)
        require(all(r["keep"] == list(range(len(r["context"]))) for series in groups.values() for r in series),
                "absolute full context carrier not preserved")
        scores = native(a, torch, groups, cfg, lock, models, receipt, start)
        guard(start, lock["limits"])
        seal = write(a.output / "score-seal.json",
                     {"study": lock["study"], "role": a.role, "frozen_protocol_pins": pins(),
                      "source_receipt_sha256": a.source_pin, "reader_wire_sha256": receipt["reader_wire_sha256"],
                      "offsets_sha256": a.offset_pin, "calibration_decision_sha256": a.dev_pin,
                      "complete": True, "all_native_access_after_generated_admission": True,
                      "scorer_labels_available": False, "admission_sha256": admitted, "scores": scores, "runtime": rt}, sync=True)
        write(terminal, {"study": lock["study"], "role": a.role, "status": "sealed-complete", "score_seal_sha256": seal,
                         "elapsed_seconds": monotonic() - start}, sync=True)
        print("E224 scored all seven checkpoints", a.role, seal, flush=True)
        return 0
    except (Budget, ValueError, RuntimeError, OSError):
        if not terminal.exists():
            write(terminal, {"study": lock["study"], "role": a.role, "status": phase + "-scoring-stop",
                             "wire_opened": phase == "native"}, sync=True)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    for name in ("source", "wire", "model-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-pin", required=True)
    release_cli(parser)
    raise SystemExit(main(parser.parse_args()))
