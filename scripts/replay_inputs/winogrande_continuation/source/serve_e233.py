"""Per-checkpoint B8 native suffix likelihood with gated role custody."""

from argparse import ArgumentParser
from collections import defaultdict
from math import ceil, isfinite
import os
from pathlib import Path
import struct
from time import monotonic

from common import bucket_for, checked, key, require, write
from geometry import build, canary
from legacy_runner import Budget, clear, generated_rows, guard, model_setup, peaks, runtime
from release_e233 import ROLES, checked_role, design, gate_cli, pins, role_assignments


def indexed_pair_map(samples, results):
    out = {}
    for request, answer in zip(samples, results, strict=True):
        i, j = request["id"], request["candidate"]
        x, terms = answer["word_nll"], answer["target_tokens"]
        require((i, j) not in out and j in (0, 1) and isfinite(x) and x >= 0.0
                and type(terms) is int and terms == len(request["target"]) and terms > 0,
                "malformed candidate likelihood result")
        out[i, j] = (float(x), terms)
    return out


def exact_pair_map(left, right):
    return set(left) == set(right) and all(a[1] == right[k][1]
                                          and struct.pack("!d", a[0]) == struct.pack("!d", right[k][0])
                                          for k, a in left.items())


def read_wire(path, receipt, cfg, lock):
    raw = checked(path, receipt["reader_wire_sha256"])
    require(set(raw) == {"study", "role", "rows"} and raw["role"] == receipt["role"] and raw["study"] == lock["study"]
            and [(r["id"], r["candidate"]) for r in raw["rows"]]
            == [(i, j) for i in range(receipt["rows"]) for j in (0, 1)],
            "sealed native candidate alignment changed")
    bins = defaultdict(list)
    for r in raw["rows"]:
        require(set(r) == {"id", "candidate", "context", "target"} and type(r["id"]) is int and type(r["candidate"]) is int
                and r["context"] and r["target"] and all(type(x) is int and 0 <= x < 128000 for x in r["context"] + r["target"]),
                "native score wire contained answer fields or non-token data")
        bins[bucket_for(len(r["context"]) + len(r["target"]) - 1, cfg)].append(r)
    shape = [{"ceil": width, "rows": len(rows), "max_target_tokens": max(len(r["target"]) for r in rows)}
             for width, rows in sorted(bins.items())]
    require(shape == receipt["shapes"], "actual token shapes differ from generated projection receipt")
    return bins


def generated_requests(width, max_target, count, seed):
    lengths = [(width + 1 - t, t) for t in (max(1, max_target - (i % 3)) for i in range(count))]
    samples = generated_rows(lengths, seed)
    return [{"id": i // 2, "candidate": i % 2, **r} for i, r in enumerate(samples)]


def measured(decoder, pad, width, requests):
    torch = decoder.torch
    torch.cuda.synchronize()
    start = monotonic()
    batch = build(torch, requests, width, pad, "cuda")
    rows = decoder.evaluate(batch, "full")
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    require(elapsed > 0, "nonpositive synchronized timing")
    return indexed_pair_map(requests, rows), elapsed


def generated_admission(decoder, pad, receipt, lock, start):
    lim = lock["limits"]
    checks = dict(lock["validation_tolerances"])
    fixture = generated_rows([(17, 1), (32, 3), (35, 4), (53, 2)], lock["generated_seed"])
    cuda_checks = canary(decoder, fixture, 64, pad, "cuda", checks)
    status = {}
    work = 0.0
    for shape in receipt["shapes"]:
        guard(start, lim)
        w = shape["ceil"]
        rows = generated_requests(w, shape["max_target_tokens"], 8, lock["generated_seed"] + w)
        warm, _ = measured(decoder, pad, w, rows)
        times = []
        for _ in range(lim["repeated_shapes"]):
            guard(start, lim)
            value, time = measured(decoder, pad, w, rows)
            require(exact_pair_map(warm, value), "same-shape generated suffix likelihood changed")
            times.append(time)
        # Preserve the physical matrix shape and offset geometry, simulating
        # changing candidate order and redistributing cases across batch rows.
        permutation = rows[1::2] + list(reversed(rows[::2]))
        permuted, _ = measured(decoder, pad, w, permutation)
        require(exact_pair_map(warm, permuted), "generated B8 candidate map changed under permutation")
        batches = ceil(shape["rows"] / 8)
        status[str(w)] = {"generated_candidate_map_permutation_exact": True, "worst_warm_seconds": max(times),
                          "planned_native_batches": batches, "generated_B8_same_shape_repeat_exact": True}
        work += (batches + lim["native_repeat_batches_per_width"]) * max(times)
    mem = peaks(decoder.torch)
    spent = monotonic() - start
    projection = spent + lim["headroom"] * work + lim["closure_s"]
    live = max(mem.values())
    return {"admitted": 0 < projection <= lim["projection_cap_s"] and 0 < live <= lim["peak_bytes"],
            "projected_all_in_s": projection, "memory": mem, "warmed_shapes": status,
            "generated_causal_and_fp32_likelihood_canary": cuda_checks, "native_wire_opened": False}


def evaluate_bins(decoder, pad, bins, lock, start):
    lim = lock["limits"]
    result, timing = {}, {}
    for width, rows in sorted(bins.items()):
        sample = []
        exact_repeats = 0
        for i in range(0, len(rows), 8):
            guard(start, lim)
            current = rows[i:i + 8]
            active, elapsed = measured(decoder, pad, width, current)
            require(set(result).isdisjoint(active), "duplicate typed candidate score")
            result.update(active)
            sample.append(elapsed)
            if i == 0:
                for _ in range(lim["native_repeat_batches_per_width"]):
                    guard(start, lim)
                    replay, _ = measured(decoder, pad, width, current)
                    require(exact_pair_map(active, replay), "real same-shape suffix likelihood changed on repeat")
                    exact_repeats += 1
            require(max(peaks(decoder.torch).values()) <= lim["peak_bytes"], "native CUDA budget exceeded")
        timing[str(width)] = {"batches": len(sample), "host_total_s": sum(sample), "host_max_s": max(sample),
                              "exact_first_batch_repeats": exact_repeats}
    data = [{"id": i, "candidate": c, "suffix_nll": q[0], "suffix_tokens": q[1]} for (i, c), q in sorted(result.items())]
    return data, timing


def main(a):
    import torch
    started = monotonic()
    cfg, lock, models, qual = design()
    receipt = checked_role(a, cfg, lock, qual)
    valid = role_assignments(cfg, a.role)
    require(0 <= a.checkpoint < len(valid), "checkpoint was not assigned to this custodied role")
    assignment = valid[a.checkpoint]
    tag = key(assignment)
    a.output.mkdir(mode=0o700)
    terminal = a.output / "terminal.json"
    envelope = {"study": lock["study"], "role": a.role, "tag": tag, "role_source_receipt_sha256": a.source_pin}
    phase = "generated"
    try:
        rt = runtime(torch, a.model_root, cfg, cfg)
        decoder, pad, meta, load = model_setup(a.model_root, assignment, cfg, models)
        g = generated_admission(decoder, pad, receipt, lock, started)
        auth = write(a.output / "generated-admission.json", {**envelope, **g, "model_load_s": load}, sync=True)
        if not g["admitted"]:
            write(terminal, {**envelope, "status": "resource-admission-stop", "admission_sha256": auth,
                             "native_wire_opened": False}, sync=True)
            return 2
        phase = "native"
        bins = read_wire(a.wire, receipt, cfg, lock)
        entries, elapsed = evaluate_bins(decoder, pad, bins, lock, started)
        require([(r["id"], r["candidate"]) for r in entries] == [(i, c) for i in range(receipt["rows"]) for c in (0, 1)],
                "ultimate score candidate denominator changed")
        peak = peaks(torch)
        decoder.stack.close()
        del decoder
        clear(torch)
        guard(started, lock["limits"])
        score_sha = write(a.output / "private-suffix-scores.json",
                          {**envelope, "frozen_protocol_pins": pins(), "reader_wire_sha256": receipt["reader_wire_sha256"],
                           "calibration_decision_sha256": a.calibration_pin, "admission_sha256": auth, "runtime": rt,
                           "model_adapter_sha256": meta["adapter_sha256"], "labels_consumed": False,
                           "timing": elapsed, "peak": peak, "candidate_scores": entries}, sync=True)
        write(terminal, {**envelope, "status": "sealed-complete", "private_score_sha256": score_sha,
                         "elapsed_seconds": monotonic() - started, "labels_consumed": False}, sync=True)
        print("E233 sealed candidate suffix scores", a.role, tag, score_sha, flush=True)
        return 0
    except (Budget, RuntimeError, ValueError, OSError):
        if not terminal.exists():
            write(terminal, {**envelope, "status": phase + "-score-stop", "labels_consumed": False}, sync=True)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--checkpoint", type=int, choices=range(7), required=True)
    for name in ("source", "wire", "model-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-pin", required=True)
    gate_cli(parser)
    raise SystemExit(main(parser.parse_args()))
