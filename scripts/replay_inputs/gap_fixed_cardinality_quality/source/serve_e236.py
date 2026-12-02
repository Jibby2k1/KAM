"""Single-checkpoint E236 hardware replay. No source answers or directions input."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil
import os
from pathlib import Path
from time import monotonic, monotonic_ns

import numpy as np

from common import HERE, checked, digest, key, read, require, write
from geometry import build, mask
from layout_e236 import Work, address, bit_rows, fp32_columns, original_work, paired_wall, raw_comparison, rot, summary_for_factor, width_promotions
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from reader import canary, label_columns, prepare_batch, synthetic
from release_e209 import add_release, design, release_args, verify_receipt
from score_e209 import authenticate_wire


def design_e236():
    cfg, lock209, models = design()
    p = HERE / "SCORE_LOCK_E236.json"
    lock = read(p)
    expected = lock["e209_original_reader_manifest_sha256"]
    require(digest(HERE / "E209_READER_STAGE.sha256") == expected, "old inference helpers changed")
    old = checked(HERE / "inherited-held-decision.json", lock["historical_e209_aggregate_sha256"])
    prior = checked(HERE / "inherited-e226-aggregate.json", lock["e226_safe_aggregate_sha256"])
    source = verify_receipt(HERE / "inherited-held-role-source.json", lock["base_role_source_sha256"],
                            "held", cfg, lock209)
    require(lock["rows"] == source["rows"] and lock["presentations"] == source["presentations"]
            and source["rows"] == old["rows"] == prior["workloads"]["8"]["items"]
            and lock["original_batch"] == cfg["batch"] == 8 and lock["checkpoint_indices"] == [0, 1, 2]
            and old["score_seal_sha256"] == lock["historical_e209_score_sha256"]
            and old["source_receipt_sha256"] == lock["base_role_source_sha256"]
            and prior["original_serving_score_seal_sha256"] == old["score_seal_sha256"],
            "cross-study source or historical offsets were changed")
    return cfg, lock209, models, lock, source


def full_only_builder(torch, rows, width, pad, device, labels):
    return build(torch, [{"context": r["context"], "target": [labels[0]]} for r in rows], width, pad, device)


def geometry_equal(torch, rows, width, pad, device, labels):
    old = prepare_batch(torch, rows, width, pad, device, labels)
    full = full_only_builder(torch, rows, width, pad, device, labels)
    keys = ("ids", "valid", "positions", "target_rows", "target_positions", "gold")
    require(all(torch.equal(getattr(old, k), getattr(full, k)) for k in keys)
            and torch.equal(mask(torch, old.valid), mask(torch, full.valid)),
            "minimized assembly changes a tensor consumed by full reader")
    return True


def readout(dec, task, pad, labels, events, optimized=False):
    t = dec.torch
    t.cuda.synchronize()
    start = monotonic_ns()
    prep = full_only_builder if optimized else prepare_batch
    batch = prep(t, task.rows, task.width, pad, "cuda", labels)
    before, after = events
    before.record()
    z = label_columns(dec, batch, labels, "full")
    after.record()
    cols = z.cpu().tolist()
    t.cuda.synchronize()
    elapsed = (monotonic_ns() - start) / 1.e9
    event_s = before.elapsed_time(after) / 1000
    require(len(cols) == len(task.rows) and elapsed > 0 and event_s > 0, "wrong observation count or bad timer")
    return fp32_columns(cols), (elapsed, event_s)


def warm_generated(dec, cfg, lock, source, pad, labels, started, events):
    lim = lock["limits"]
    t = dec.torch
    structure = canary(dec, pad, labels, cfg)
    widths = sorted(int(w) for w in source["width_buckets"])
    admission = {}
    for width in widths:
        for count in (1, 8, 16):
            rows = tuple(synthetic(count, width, lock["canary_seed"] + width + count))
            a = Work(width, rows)
            require(geometry_equal(t, rows, width, pad, "cuda", labels), "generated full assembly differing geometry")
            value, _ = readout(dec, a, pad, labels, events)
            trial = []
            for _ in range(lim["warm_repeats"]):
                guard(started, lim)
                acc, both = readout(dec, a, pad, labels, events)
                require(bit_rows(value, acc).all(), "generated exact repeated label columns changed")
                trial.append(both[0])
            lean, _ = readout(dec, a, pad, labels, events, True)
            require(bit_rows(value, lean).all(), "generated full-only assembly changes logits")
            admission[width, count] = max(trial)
    # Upper bound promotion cases before opening the private width-pair stream.
    total_calls = Counter()
    for j, width in enumerate(widths):
        n = int(source["width_buckets"][str(width)])
        full, tail = divmod(n, 8)
        groups = full + int(tail != 0)
        total_calls[width, 8] += groups * (2 + 2 * lock["full_assembly_repeats"]) + 4
        total_calls[width, 1] += full
        total_calls[width, 16] += full
        for elevated in widths[j+1:]:
            total_calls[elevated, 8] += groups
    projected = monotonic()-started + lim["closure_s"] + lim["headroom"] * sum(
        n * admission[wq] for wq, n in total_calls.items()
    )
    peak = peaks(t)
    return {"go": projected <= lim["projection_s"] and max(peak.values()) <= lim["peak_bytes"], "wire_opened": False,
            "runtime_projection_seconds": projected, "gpu_peak_bytes": peak, "generated_canary": structure,
            "max_warm_seconds": {f"{w}/{q}": n for (w, q), n in admission.items()},
            "maximum_planned_calls_from_count_only_receipt": {f"{w}/{q}": n for (w, q), n in total_calls.items()}}


def original_scores(dir_path, lock, cfg, source, tag, model):
    # This function reads one historical model score receipt in HPG custody only.
    verdict = checked(dir_path / "terminal.json", lock["historical_e209_terminal_sha256"])
    pin = lock["historical_e209_score_sha256"]
    seal = checked(dir_path / "score-seal.json", pin)
    require(verdict["role"] == seal["role"] == "held" and verdict["status"] == "sealed-complete"
            and verdict["score_seal_sha256"] == pin and seal["complete"] is True
            and seal["source_receipt_sha256"] == lock["base_role_source_sha256"] and seal["runtime"] == cfg["runtime"]
            and seal["reader_wire_sha256"] == source["reader_wire_sha256"] and seal["scorer_labels_available"] is False
            and seal["offsets_sha256"] == source["offsets_sha256"], "historical native inference custody changed")
    item = checked(dir_path / f"private-{tag}.json", seal["scores"][tag])
    require(item["tag"] == tag and item["role"] == "held" and item["adapter_sha256"] == model["adapter_sha256"]
            and item["score_source_pin"] == lock["base_role_source_sha256"] and item["reader_wire_sha256"] == source["reader_wire_sha256"]
            and [(r["id"], r["view"]) for r in item["by_view"]] == [(i, j) for i in range(lock["rows"]) for j in (0, 1)],
            "matched old model raw logits or carrier coordinates changed")
    return {address(row): value for row, value in zip(item["by_view"],
             fp32_columns([r["label_logits"] for r in item["by_view"]]), strict=True)}, seal["scores"][tag]


def by_shape(task, columns):
    return dict(zip(map(address, task.rows), columns, strict=True))


def baseline_replay(dec, tasks, history, pad, labels, lock, start, events):
    values = {}
    for batch in tasks:
        guard(start, lock["limits"])
        current, _ = readout(dec, batch, pad, labels, events)
        values.update(by_shape(batch, current))
    require(values.keys() == history.keys(), "native historical replay did not cover every view")
    order = sorted(values)
    return values, raw_comparison([history[i] for i in order], [values[i] for i in order], lock)


def limits_check(t, lim):
    require(max(peaks(t).values()) <= lim["peak_bytes"], "native replay reached allocator cap")


def native_factors(dec, tasks, original_ceiling, base, pad, labels, lock, start, events):
    collected = {name: {} for name in ("padding_width_only", "batch_B8_to_B1", "batch_B8_to_B16",
                                       "row_placement_only", "full_only_assembly")}
    lim = lock["limits"]
    # Warm in each exact inherited physical shape, including short tails.
    shapes = {(b.width, len(b.rows)) for b in tasks}
    for w, n in sorted(shapes):
        warm = Work(w, tuple(synthetic(n, w, lock["canary_seed"] + n + w)))
        for lean in (False, True):
            guard(start, lim)
            readout(dec, warm, pad, labels, events, lean)
    timed = []
    mask_exact = True
    for rank, b in enumerate(tasks):
        guard(start, lim)
        reference = np.array([base[address(row)] for row in b.rows], dtype=np.float32)
        repeats = []
        for j in range(lock["full_assembly_repeats"]):
            cell = [None, None]
            for q in ((0, 1) if (rank + j) % 2 == 0 else (1, 0)):
                guard(start, lim)
                labels_observed, duration = readout(dec, b, pad, labels, events, bool(q))
                exact = bool(bit_rows(reference, labels_observed).all())
                if q == 0:
                    require(exact, "repeated original layout changed under the same checkpoint")
                else:
                    mask_exact = mask_exact and exact
                    if j == 0:
                        collected["full_only_assembly"].update(by_shape(b, labels_observed))
                    else:
                        prior = [collected["full_only_assembly"][address(r)] for r in b.rows]
                        require(bit_rows(prior, labels_observed).all(), "same optimized assembly changed on repeat")
                cell[q] = duration
            repeats.append(cell)
        timed.append(repeats)
        for promoted, at in width_promotions(b, original_ceiling):
            guard(start, lim)
            alt, _ = readout(dec, promoted, pad, labels, events)
            for j in at:
                collected["padding_width_only"][address(b.rows[j])] = alt[j]
        if len(b.rows) == lock["original_batch"]:
            guard(start, lim)
            crop, _ = readout(dec, Work(b.width, b.rows[:1]), pad, labels, events)
            add, _ = readout(dec, Work(b.width, b.rows + b.rows), pad, labels, events)
            collected["batch_B8_to_B1"][address(b.rows[0])] = crop[0]
            collected["batch_B8_to_B16"].update(by_shape(b, add[:8]))
        same_n, imap = rot(b, lock["rotation"])
        guard(start, lim)
        if any(i != j for i, j in enumerate(imap)):
            reord, _ = readout(dec, same_n, pad, labels, events)
            collected["row_placement_only"].update(by_shape(b, reord[list(imap)]))
        limits_check(dec.torch, lim)
    results = {name: summary_for_factor(base, candidate, lock, complete_pool=name != "batch_B8_to_B1")
               for name, candidate in collected.items()}
    timing = paired_wall(timed, lock)
    host = timing["host"]
    assembly_pass = bool(mask_exact and host["p95_no_regression"]
                         and host["paired_work_unit_conditional_95"][0] > lock["assembly_host_saving_lower_95_gate"])
    return results, {"timing": timing, "work_units": len(tasks), "three_paired_native_repeats": True,
                     "candidate_label_columns_held_exact": mask_exact, "material_safe_assembly_speedup": assembly_pass}


def main(a):
    import torch
    started = monotonic()
    cfg, lock209, models, lock, source = design_e236()
    release_args(a, lock209, source)
    require(a.slot < len(lock["checkpoint_indices"]), "unknown preregistered checkpoint index")
    assignment = cfg["checkpoints"][lock["checkpoint_indices"][a.slot]]
    tag = key(assignment)
    a.output.mkdir(mode=0o700)
    terminal = a.output / "terminal.json"
    p = "generated"
    env = {"study": lock["study"], "tag": tag, "role": "held", "source_sha256": lock["base_role_source_sha256"],
           "historical_e209_score_sha256": lock["historical_e209_score_sha256"],
           "experiment_lock_sha256": digest(HERE / "SCORE_LOCK_E236.json")}
    try:
        rt = runtime(torch, a.model_root, cfg, cfg)
        dec, pad, meta, load = model_setup(a.model_root, assignment, cfg, models)
        labels = source["label_ids"]
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        admission = warm_generated(dec, cfg, lock, source, pad, labels, started, events)
        admit_pin = write(a.output / "generated-admission.json", {**env, **admission, "model_load_seconds": load}, sync=True)
        if not admission["go"]:
            write(terminal, {**env, "status": "generated-resource-stop", "admission_sha256": admit_pin}, sync=True)
            return 2
        p = "historical-native-replay"
        original = authenticate_wire(a.wire, source, cfg, lock209)
        tasks, own_width = original_work(original, lock["rows"], lock["original_batch"])
        hist, historical_model_pin = original_scores(a.historical, lock, cfg, source, tag, models[tag])
        base, match = baseline_replay(dec, tasks, hist, pad, labels, lock, started, events)
        admission_link = {**env, "runtime": rt, "adapter_sha256": meta["adapter_sha256"], "generated_admission_sha256": admit_pin,
                          "historical_checkpoint_private_digest": historical_model_pin,
                          "complete_baseline_raw_comparison": match, "labels_or_directions_opened": False,
                          "per_case_values_written": False}
        if match["exact_two_column_bitwise_matches"] != lock["presentations"]:
            result = write(a.output / "aggregate.json", {**admission_link, "native_factor_evaluated": False}, sync=True)
            write(terminal, {**env, "status": "historical-reference-mismatch", "aggregate_sha256": result}, sync=True)
            return 3
        p = "native-factor-replay"
        reports, assembly = native_factors(dec, tasks, own_width, base, pad, labels, lock, started, events)
        memory = peaks(torch)
        dec.stack.close()
        del dec
        clear(torch)
        guard(started, lock["limits"])
        result = write(a.output / "aggregate.json", {**admission_link, "native_factor_evaluated": True,
                       "number_original_batches": len(tasks), "factor_outcomes": reports,
                       "assembly_paired_resource": assembly, "peak_gpu": memory}, sync=True)
        write(terminal, {**env, "status": "sealed-complete", "aggregate_sha256": result,
                         "elapsed_seconds": monotonic() - started}, sync=True)
        print("E236 count-only replay", tag, result, flush=True)
        return 0
    except (TypeError, ValueError, OSError, RuntimeError, Budget):
        if not terminal.exists():
            write(terminal, {**env, "status": p + "-stop"}, sync=True)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "historical", "model-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True, choices=(0, 1, 2))
    add_release(parser)
    args = parser.parse_args()
    args.role = "held"
    raise SystemExit(main(args))
