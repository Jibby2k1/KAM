"""Generated preflight then role-free E241 scoring of the exact E225 blind wire."""
from argparse import ArgumentParser
from hashlib import sha256
from math import fsum
from pathlib import Path
from time import monotonic
import os

from common import checked, digest, read, require, validate_public, write
from distal_geometry import build, scalar_audit
from late_e241 import ACTIVE, ARMS, HERE, MODES, WIDTH_STEPS, pool, setup, suite
from legacy_runner import peaks, runtime
from probe import timing_rows
from run_crossover import opened
from runner import validate_distal_wire
from verify_e232 import EXPECTED_COUNTS


def cuda_batch(dec, batch, limits, observe=None):
    torch = dec.torch
    torch.cuda.synchronize()
    start = monotonic()
    outputs, telemetry = suite(dec, batch, limits, observe)
    torch.cuda.synchronize()
    return outputs, telemetry, monotonic() - start


def future_gate(dec, pad, lock, suite_limits, device="cuda"):
    torch = dec.torch
    gen = lock["generated_future_token_mutation"]
    width, steps = gen["width"], gen["tokens_per_word"]
    base = timing_rows([(width+1-steps, steps)]*lock["batch"], gen["seed"])
    later = [dict(r, target=[r["target"][0] + 1, *r["target"][1:]]) for r in base]
    original, mutant = (build(torch, x, width, pad, device) for x in (base, later))
    scalar_audit(torch, original)
    scalar_audit(torch, mutant)
    delta = original.ids != mutant.ids
    want = torch.zeros_like(delta)
    want[:, -1] = True
    require(torch.equal(delta, want) and torch.equal(original.target_rows, mutant.target_rows) and
            torch.equal(original.target_positions, mutant.target_positions) and
            torch.equal(original.positions, mutant.positions), "Future test changed more than the later input")
    before = original.target_positions == (width-2)
    after = original.target_positions == (width-1)
    require(int(before.sum()) == int(after.sum()) == len(base), "Wrong future test positions")
    def traces(b):
        saved = {}
        def collect(arm, mode, values):
            if (arm, mode) in saved:
                raise ValueError("Duplicate future check")
            def h(mask):
                bits = values[mask].detach().contiguous().view(torch.int16).cpu().numpy().tobytes()
                return sha256(bits).digest()
            saved[arm, mode] = h(before), h(after)
        suite(dec, b, suite_limits, collect)
        return saved
    a, b = traces(original), traces(mutant)
    expected = {(arm,m) for arm in ARMS for m in (MODES if arm == "no_op" else ACTIVE)}
    require(set(a) == set(b) == expected and all(a[k][0] == b[k][0] for k in expected),
            "Future input changed earlier raw full-vocabulary bits in a registered arm")
    changed = {arm: sum(a[k][1] != b[k][1] for k in expected if k[0] == arm) for arm in ARMS}
    require(all(changed.values()), "Future mutation did not change at least one later projection in every arm")
    return {"earlier_exact_comparisons": len(expected), "later_changed_modes_by_arm": changed,
            "changed_future_ids_only": len(base), "width": width, "positions_per_word": steps}


def preflight(dec, pad, cfg, source, lock, limits, start, guard):
    shapes = validate_public(source, cfg)
    receipts = {}
    for index, shape in enumerate(shapes):
        width, tw = shape["ceiling"], shape["max_target_tokens"]
        require(WIDTH_STEPS[width] == tw, "Fixed E232 width changed")
        rows = timing_rows([(width+1-tw,tw)]*cfg["batch"], lock["preflight_generated_e232_seed"]+index)
        batch = build(dec.torch, rows, width, pad, "cuda")
        guard()
        _, warm, warm_s = cuda_batch(dec, batch, limits)
        guard()
        _, timed, seconds = cuda_batch(dec, batch, limits)
        for trial in (warm, timed):
            require(trial["all_numeric_gates"] is True and trial["parity_counts"] == EXPECTED_COUNTS and
                    trial["full_shape"] == [cfg["batch"],width] and trial["target_steps"] == cfg["batch"]*tw,
                    "Generated inherited parity, shape or arithmetic gate failed")
        receipts[str(width)] = {"warm_s": warm_s, "recorded_s": seconds,
                                "raw_and_original_e225_parity": True, "pre_post_numerical_pass": True}
    guard()
    future = future_gate(dec, pad, lock, limits)
    memory = guard()
    limits = lock["limits"]
    projected = fsum(((s["rows"]+7)//8) * max(receipts[str(s["ceiling"])]["warm_s"],
                       receipts[str(s["ceiling"])]["recorded_s"]) for s in shapes)
    elapsed = monotonic() - start
    all_in = elapsed + limits["headroom"]*projected + limits["closeout_s"]
    return {"go": 0 < all_in <= limits["max_projected_s"], "by_width": receipts, "future": future,
            "spent_pre_wire_s": elapsed, "projected_main_s": projected, "projected_all_in_s": all_in,
            "peak_device": memory, "wire_opened": False, "roles_available": False,
            "e232_admission_sha256": lock["e232_admission_sha256"], "e232_summary_sha256": lock["e232_summary_sha256"]}


def actual(args, dec, pad, cfg, source, e222, lock, guard):
    wire = checked(args.blind, lock["source_wire_sha256"])
    vocab = read(args.model_root/"model"/"config.json")["vocab_size"]
    bins = validate_distal_wire(wire, source, cfg, vocab)
    all_outputs = {arm: {m: [] for m in (MODES if arm == "no_op" else ACTIVE)} for arm in ARMS}
    numerical = []
    for width, rows in bins.items():
        for offset in range(0, len(rows), cfg["batch"]):
            guard()
            block = rows[offset:offset+cfg["batch"]]
            batch = build(dec.torch, block, width, pad, "cuda")
            outputs, z, seconds = cuda_batch(dec, batch, e222["limits"])
            numerical.append({**z, "width": width, "index": len(numerical), "seconds": seconds})
            for arm, modes in outputs.items():
                for m, values in modes.items():
                    all_outputs[arm][m].extend(dict(r, id=data["id"]) for r,data in zip(values, block, strict=True))
    for modes in all_outputs.values():
        for values in modes.values():
            values.sort(key=lambda r: r["id"])
            require([r["id"] for r in values] == list(range(lock["words"])), "Frozen blind output roster changed")
    guard()
    return all_outputs, numerical, pool(numerical, lock, e222["limits"], source)


def run(args):
    import torch

    torch.set_num_threads(1)
    start = monotonic()
    args.work.mkdir(mode=0o700)
    term = args.work/"terminal.json"
    wire_opened = False
    phase = "ancestry"
    try:
        lock, norm_audit, (cfg, _, _, source, base, models, e222, _) = setup()
        env = runtime(torch, args.model_root, cfg, base)
        caps = lock["limits"]
        def guard():
            memory = peaks(torch)
            require(monotonic()-start < caps["application_s"] and
                    max(memory.values()) <= caps["allocator_cap_bytes"], "Fixed application or GPU allocator limit")
            return memory
        phase = "generated_pre_wire"
        with torch.inference_mode():
            dec, pad, meta, load = opened(args, lock["checkpoint"], cfg, models)
            try:
                require(meta["adapter_sha256"] is None, "Untouched checkpoint unexpectedly has an adapter")
                admit = preflight(dec, pad, cfg, source, lock, e222["limits"], start, guard)
                admit_sha = write(args.work/"admission.json", {**admit, "checkpoint_load_s": load,
                                  "rms_source": norm_audit}, sync=True)
                if not admit["go"]:
                    write(term, {"status": "generated-resource-stop", "wire_opened": False, "grade_ready": False,
                                 "admission_sha256": admit_sha}, sync=True)
                    raise SystemExit(2)
                guard()
                phase = "blind_native"
                wire_opened = True
                scores, batch_records, pooled = actual(args, dec, pad, cfg, source, e222, lock, guard)
                peak = guard()
                if not pooled["all_passed"]:
                    stop_sha = write(args.work/"numerical-stop.json", {"aggregate_only": True, "pooled": pooled,
                                     "wire_opened": True, "roles_available": False, "score_rows_sealed": False}, sync=True)
                    write(term, {"status": "blind-native-numerical-stop", "wire_opened": True, "grade_ready": False,
                                 "admission_sha256": admit_sha, "stop_sha256": stop_sha}, sync=True)
                    raise SystemExit(2)
                private_sha = write(args.work/"private-blinded-scores.json", {"arms": scores, "numeric_batches": batch_records,
                                    "pooled": pooled, "peak": peak}, sync=True)
            finally:
                dec.stack.close()
        seal = write(args.work/"score-seal.json", {"study": lock["study"], "checkpoint": lock["checkpoint"],
                     "wire_sha256": lock["source_wire_sha256"], "roles_available": False, "tensors_persisted": False,
                     "admission_sha256": admit_sha, "private_sha256": private_sha, "runtime": env,
                     "protocol_sha256": digest(HERE/"PROTOCOL_E241.md"), "lock_sha256": digest(HERE/"LOCK_E241.json"),
                     "manifest_sha256": args.manifest, "prior_e232_admission_sha256": lock["e232_admission_sha256"],
                     "wire_opened_after_all_generated_checks": True, "native_pooled_gate": True}, sync=True)
        write(term, {"status": "blinded-sealed-awaiting-historical-parity", "wire_opened": True, "grade_ready": True,
                     "seal_sha256": seal, "elapsed_seconds": monotonic()-start}, sync=True)
        print("E241 sealed blinded scalar records", seal, flush=True)
    except (RuntimeError, ValueError, OSError) as error:
        if not term.exists():
            write(term, {"status": phase + "-technical-stop", "wire_opened": wire_opened,
                         "roles_available": False, "grade_ready": False, "error_type": type(error).__name__}, sync=True)
        raise


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("model-root", "blind", "work"):
        p.add_argument("--"+item, type=Path, required=True)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    os.umask(0o077)
    run(args)
