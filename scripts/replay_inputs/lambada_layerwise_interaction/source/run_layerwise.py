"""Generated admission then blind E214 source replay, using the pinned E200 reader."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, read, require, validate_public, write
from crossover import MODES
from distal_geometry import build
from geometry import raw_equal
from layerwise import ENERGY, STATS, TargetTrace, layer_stage, suite, topology
from legacy_runner import clear, guard, peaks, projection, runtime
from probe import full_fixture_rows, timing_rows
from run_crossover import opened
from run_decomposition import locked as e200_lock
from runner import validate_distal_wire


def locked():
    cfg, parent, source, base, models = e200_lock()
    lock = read(HERE / "LAYERWISE_LOCK.json")
    require(lock["checkpoints"] == cfg["checkpoints"][:3] and
            lock["parent_protocol_sha256"] == digest(HERE / "PROSPECTIVE.md") and
            lock["layers"] == sorted(set(lock["layers"])) and lock["layers"][0] == 0
            and lock["layers"][-1] == 31 and {7, 14, 21, 27} <= set(lock["layers"])
            and parent["source_wire_sha256"] == source["held_wire_sha256"]
            and lock["use_final_norm_rescaling_arm"] is False,
            "Pinned checkpoint, coverage, scope or source commitment changed")
    return cfg, parent, lock, source, base, models


def generated_canary(dec, b, layers, arm):
    torch = dec.torch
    with torch.inference_mode():
        baseline = {m: dec.logits(b, m) for m in MODES}
        changed = set()
        with TargetTrace(dec, layers, verify_head=True) as trace:
            for mode, old in baseline.items():
                observed, states = trace.run(b, mode)
                require(observed.dtype == torch.bfloat16 and raw_equal(torch, observed, old),
                        "Frozen vocabulary logits changed with boundary hooks")
                if mode in MODES[2:]:
                    for i in layers:
                        if not raw_equal(torch, states[layer_stage(i,"native_exit")], states[layer_stage(i,"post_hook_exit")]):
                            changed.add(i)
        require(arm != "pretrained" or not changed, "Untouched checkpoint had a modifying registered layer hook")
    return {"raw_logits_exact_all_ten": True, "gathered_head_boundary_checked": True,
            "native_vs_post_hook_different_at_selected_layers": sorted(changed)}


def measured(dec, trace, active, width, pad, lock):
    torch = dec.torch
    torch.cuda.synchronize()
    started = monotonic()
    result = suite(dec, build(torch, active, width, pad, "cuda"), trace, lock)
    torch.cuda.synchronize()
    return result, monotonic() - started


def preflight(args, cfg, lock, source, models, started):
    import torch

    limits = lock["limits"]
    timings = {}
    shapes = validate_public(source, cfg)
    for assignment in lock["checkpoints"]:
        guard(started, limits)
        tag = key(assignment)
        dec, pad, _, load = opened(args, assignment, cfg, models)
        b = build(torch, full_fixture_rows(lock["generated_seed"]), 64, pad, "cuda")
        canary = generated_canary(dec, b, lock["layers"], assignment[-1])
        result = {}
        closure = 0.
        sample = None
        with TargetTrace(dec, lock["layers"]) as trace:
            for j, shape in enumerate(shapes):
                width, t = shape["ceiling"], shape["max_target_tokens"]
                rows = timing_rows([(width+1-t,t)] * cfg["batch"], lock["generated_seed"]+1+j)
                seconds = []
                for k in range(1+limits["repeated_shapes"]):
                    guard(started, limits)
                    sample, elapsed = measured(dec, trace, rows, width, pad, lock)
                    closure = max(closure, sample[-1])
                    if k:
                        seconds.append(elapsed)
                result[str(width)] = {"full_ten_mode_two_center_hook_suite": seconds}
        peak = peaks(torch)
        dec.stack.close()
        del dec, b, trace
        unload = clear(torch)
        io = args.work / "generated-scalar-io-trial.json"
        original, hidden, _ = sample
        then = monotonic()
        write(io, {"by_mode": {m: [dict(original[m][j%len(hidden)], id=j) for j in range(cfg["rows"])]
                               for m in MODES},
                   "blind": [dict(hidden[j%len(hidden)], id=j) for j in range(cfg["rows"])]}, sync=True)
        flush = monotonic() - then
        io.unlink()
        timings[tag] = {"load_s": load, "unload_s": unload, "flush_s": flush, "peak": peak,
                        "seconds_by_shape_mode": result, "generated_canary": canary,
                        "maximum_scaled_energy_closure_error": closure}
    elapsed = monotonic() - started
    return {**projection(timings, elapsed, shapes, limits, len(lock["checkpoints"])),
            "limits": limits, "checkpoints": timings, "held_wire_opened": False, "roles_available": False,
            "generated_elapsed_s": elapsed, "full_mode_count": len(MODES)}


def actual(args, cfg, lock, source, models, started):
    import torch

    wire = checked(args.held, source["held_wire_sha256"])
    vocab = read(args.model_root/"model"/"config.json")["vocab_size"]
    by_width = validate_distal_wire(wire, source, cfg, vocab)
    limits = lock["limits"]
    seals = {}
    for assignment in lock["checkpoints"]:
        guard(started, limits)
        tag = key(assignment)
        dec, pad, meta, load = opened(args, assignment, cfg, models)
        original = {m: [] for m in MODES}
        blind, timing = [], {}
        closure = 0.
        with TargetTrace(dec, lock["layers"]) as trace:
            for width, incoming in by_width.items():
                durations = []
                for offset in range(0, len(incoming), cfg["batch"]):
                    guard(started, limits)
                    active = incoming[offset:offset+cfg["batch"]]
                    (scores, summaries, err), seconds = measured(dec, trace, active, width, pad, lock)
                    require(max(peaks(torch).values()) <= limits["allocator_cap_bytes"], "Live allocator exceeded cap")
                    for m in MODES:
                        original[m].extend(dict(x, id=row["id"]) for x, row in zip(scores[m],active,strict=True))
                    blind.extend(dict(x, id=row["id"]) for x, row in zip(summaries,active,strict=True))
                    durations.append(seconds)
                    closure = max(closure, err)
                require(bool(durations), "Incomplete original width roster")
                timing[str(width)] = {"batches": len(durations), "total_seconds": sum(durations),
                                      "max_batch_seconds": max(durations)}
        require(sum(t["batches"] for t in timing.values()) == source["b8_batches_per_mode"], "Exact B8 roster shifted")
        for rows in (*original.values(), blind):
            rows.sort(key=lambda x:x["id"])
            require([x["id"] for x in rows] == list(range(cfg["rows"])), "Original scalar roster incomplete")
        seals[tag] = write(args.work/f"private-{tag}.json", {"checkpoint": tag, "adapter_sha256": meta["adapter_sha256"],
            "held_wire_sha256": source["held_wire_sha256"], "by_mode": original, "blind": blind,
            "embedding_invariant_all_ten": True, "maximum_scaled_energy_closure_error": closure,
            "timing_by_width": timing, "model_load_s": load, "peak": peaks(torch)}, sync=True)
        dec.stack.close()
        del dec, trace
        clear(torch)
    return seals


def main(args):
    import torch

    started = monotonic()
    args.work.mkdir(mode=0o700)
    terminal = args.work / "terminal.json"
    stage = "generated"
    try:
        cfg, _, lock, source, base, models = locked()
        fixture = checked(HERE/"layerwise-cpu-fixture.json", args.fixture)
        require(fixture["passed"] and fixture["measurement_sha256"] == args.protocol == digest(HERE/"MEASUREMENT.md")
                and fixture["lock_sha256"] == args.lock == digest(HERE/"LAYERWISE_LOCK.json"), "Changed E214 source lock")
        observed = runtime(torch, args.model_root, cfg, base)
        admission = preflight(args, cfg, lock, source, models, started)
        admit = write(args.work/"timing-admission.json", admission, sync=True)
        if not admission["go"]:
            write(terminal, {"status": "resource-stop-before-wire", "held_wire_opened": False,
                             "admission_sha256": admit}, sync=True)
            raise SystemExit(2)
        stage = "actual"
        hashes = actual(args, cfg, lock, source, models, started)
        guard(started, lock["limits"])
        stages, residual, edges = topology(lock["layers"])
        seal = write(args.work/"score-seal.json", {"study": lock["study"], "runtime": observed, "modes": MODES,
            "stages": stages, "residual_stream": residual, "edges": edges, "stat_fields": STATS, "energy_fields": ENERGY,
            "measurement_sha256": args.protocol, "fixture_sha256": args.fixture, "lock_sha256": args.lock,
            "admission_sha256": admit, "held_wire_opened_after_admission": True, "roles_available": False,
            "hidden_or_vocab_vectors_persisted": False, "same_e200_wire_sha256": source["held_wire_sha256"],
            "source_receipt_sha256": cfg["source_receipt_sha256"], "record_sha256": hashes}, sync=True)
        write(terminal, {"status": "sealed-complete", "held_wire_opened": True, "score_seal_sha256": seal,
                         "elapsed_seconds": monotonic()-started}, sync=True)
        print("E214 sealed three blinded checkpoint records", seal, flush=True)
    except (AssertionError, ValueError, RuntimeError, OSError):
        if not terminal.exists():
            write(terminal, {"status": stage+"-execution-stop", "held_wire_opened": stage=="actual",
                             "grade_ready": False}, sync=True)
        raise


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("model-root","work","held"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("protocol","lock","fixture"):
        p.add_argument("--"+name,required=True)
    main(p.parse_args())
