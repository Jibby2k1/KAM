#!/usr/bin/env python3
"""Replay the exact TinyStories KAM recipe with routing statistics on request."""

import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from subprocess import check_output
from tempfile import TemporaryDirectory

import torch

import kam_tinystories_10m_fresh as fresh
import profile_kam_tinystories_bottlenecks as profiler
import profile_kam_tinystories_l4_pilot as pilot

PROTOCOL = "kam-ld01-tinystories-10m-lazy-replay-v1"
ARM = "T-KAM-F"
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ARRAY = "53640093"
REFERENCE_INDICES = (0, 2, 4)
REFERENCE_STAGE = "kam_tinystories_10m_fresh_dec01_v1"
ORIGINAL_SHA = "8242f34888e098975d61bac7da05c9ab1c5eb49e472f136bad5fbd37449f2ee2"
PROFILER_SHA = "383fb8beb16d5a16d4e4eba3bd92efcfe550a3f36f2189534a2f7ff95a5c7ccd"
SOURCES = ("scripts/kam_tinystories_10m_lazy.py", "slurm/tinystories_10m_lazy.sbatch")
FINGERPRINT_FIELDS = {"step", "model", "optimizer", "sampler", "rng"}


def digest_str(text):
    return sha256(text.encode()).hexdigest()


def lock_for(work, history):
    original = work / "manifest.json"
    trace = work / "bottlenecks-manifest.json"
    assert pilot.digest(original) == ORIGINAL_SHA and pilot.digest(trace) == PROFILER_SHA
    registered, measured = fresh.read(original), fresh.read(trace)
    assert measured["arm_settings"][profiler.LAZY] == [False, False, True]
    assert pilot.digest(ROOT / "scripts/profile_kam_tinystories_bottlenecks.py") == measured["source_sha256"][
        "scripts/profile_kam_tinystories_bottlenecks.py"]
    for seed in fresh.SEEDS:
        fresh.lock_inputs(work, history, seed)
    return {
        "protocol": PROTOCOL,
        "base_manifest_sha256": ORIGINAL_SHA,
        "treatment_profile_manifest_sha256": PROFILER_SHA,
        "source_sha256": {name: pilot.digest(ROOT / name) for name in SOURCES},
        "seed_pairs": list(fresh.SEEDS),
        "paired_original_array": REFERENCE_ARRAY,
        "paired_original_indices": list(REFERENCE_INDICES),
        "arm": ARM,
        "treatment": "Compute routing statistics only on explicit request. Keep exact top-four validation and native advanced value gather.",
        "treatment_outputs": "Separate replay/rows directory using exact source checkpoint schema, with a replay binding receipt per seed.",
        "architecture": registered["architecture"],
        "optimizer": registered["optimizer"],
        "checkpoint_steps": registered["checkpoint_steps"],
        "training_labels": [step * fresh.BATCH_LABELS for step in fresh.STEPS],
        "training_input_hashes": {seed: row["start_file_sha256"] for seed, row in registered["trials"].items()},
        "split_sha256": {name: cell["raw_129_byte_window_sha256"] for name, cell in registered["heldout_window_seal"].items()},
        "finalization_gate": "All six Slurm tasks accepted with exit code 0:0 on one L4 each before reading references or metrics.",
        "model_gate": "Bitwise equality of canonical state-dict tensor hashes at all seven ages for all three seeds.",
        "score_gate": "Exact registered aggregate validation metric equality at seven ages, and fixed final test metric equality, on all seeds.",
        "fidelity_gate": "Both fit receipts verify frozen keys and same source bytes, schedule and optimizer. Both resume receipts satisfy the original exact native or strict deterministic resume decision.",
        "timing_scope": "Original synchronized fit totals excluding diagnostics, plus Slurm elapsed separately. Reuse original module and environment on an L4.",
        "export_scope": "Only aggregate decisions, metrics, timing and SHA-256 receipts. Model tensors, checkpoints and resume receipts remain on cluster.",
    }


def preflight(work, history):
    stamp = work / "lazy-manifest.json"
    assert fresh.read(stamp) == lock_for(work, history)
    return stamp


@contextmanager
def lazy_factory():
    original = pilot.make

    def make(legacy, arm, seed, device):
        assert arm == ARM
        net, optimizer = original(legacy, arm, seed, device)
        profiler.configure(net, False, False, True)
        return net, optimizer

    try:
        pilot.make = make
        yield
    finally:
        pilot.make = original


def bind(work, rows, seed, smoke):
    folder = rows / f"{seed}-{ARM}"
    return {
        "protocol": PROTOCOL,
        "lazy_manifest_sha256": pilot.digest(work / "lazy-manifest.json"),
        "base_manifest_sha256": ORIGINAL_SHA,
        "seed": seed,
        "arm": ARM,
        "smoke": smoke,
        "fit_sha256": pilot.digest(folder / "fit.json"),
        "resume_sha256": pilot.digest(folder / "resume.json"),
    }


def replay(phase, work, history, corpus, output, seed, smoke):
    preflight(work, history)
    assert output.resolve().is_relative_to(work.resolve())
    assert output.name == "rows" and output.resolve() != work.resolve()
    with lazy_factory():
        if phase == "fit":
            fresh.train(work, history, corpus, output, ARM, seed, smoke)
        else:
            fresh.verify_resume(work, history, corpus, output, ARM, seed, smoke)
            folder = output / f"{seed}-{ARM}"
            fresh.save_receipt(folder / "lazy-replay.json", bind(work, output, seed, smoke))


def require_all_jobs(replay_array):
    assert re.fullmatch(r"[0-9]+", replay_array) and replay_array != REFERENCE_ARRAY
    jobs = {
        seed: {"reference": f"{REFERENCE_ARRAY}_{ref}", "requested_only": f"{replay_array}_{idx}"}
        for idx, (seed, ref) in enumerate(zip(fresh.SEEDS, REFERENCE_INDICES, strict=True))
    }
    wanted = {job for row in jobs.values() for job in row.values()}
    fields = "JobID,State,ExitCode,ElapsedRaw,Account,AllocTRES"
    receipt = check_output(["sacct", "-X", "-P", "-j", ",".join(sorted(wanted)), "-o", fields], text=True)
    raw = list(csv.DictReader(io.StringIO(receipt), delimiter="|"))
    cells = {cell["JobID"]: cell for cell in raw}
    assert len(raw) == len(wanted) and set(cells) == wanted, "waiting for all six exact Slurm tasks"
    for job, cell in cells.items():
        assert cell["State"] == "COMPLETED" and cell["ExitCode"] == "0:0", (job, cell["State"])
        assert "gres/gpu:l4=1" in cell["AllocTRES"].split(",") and int(cell["ElapsedRaw"]) > 0, job
    return {seed: {name: cells[id_] for name, id_ in pair.items()} for seed, pair in jobs.items()}, digest_str(receipt)


def model_bytes(state):
    signature = sha256()
    for name, tensor in sorted(state.items()):
        stored = tensor.detach().cpu().contiguous()
        descriptor = json.dumps([name, str(stored.dtype), list(stored.shape)], separators=(",", ":"))
        signature.update(descriptor.encode() + b"\0")
        signature.update(memoryview(stored.reshape(-1).view(torch.uint8).numpy()))
    return signature.hexdigest()


def verified_snapshot(path, digest, seed, step):
    assert pilot.digest(path) == digest, path.name
    saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    assert (saved["manifest_sha256"], saved["arm"], saved["seed"], saved["step"]) == (
        ORIGINAL_SHA, ARM, seed, step), path.name
    state = saved["model"]
    assert state and all(torch.is_tensor(tensor) for tensor in state.values())
    return model_bytes(state), len(state)


def verify_aggregates(cell, count):
    assert set(cell) == fresh.METRIC_FIELDS and cell["next_byte_labels"] == count
    assert all(math.isfinite(x) for x in cell.values())
    assert 0 <= cell["accuracy"] <= 1 and cell["nll"] >= 0
    assert math.isclose(math.exp(cell["nll"]), cell["byte_perplexity"], rel_tol=1e-12)
    assert math.isclose(cell["nll"] / math.log(2), cell["bits_per_byte"], rel_tol=1e-12)


def verify_fit(rows, original, seed, smoke):
    folder = rows / f"{seed}-{ARM}"
    fit_path = folder / "fit.json"
    resume_path = folder / "resume.json"
    fit, resume = fresh.read(fit_path), fresh.read(resume_path)
    for item in (fit, resume):
        assert (item["manifest_sha256"], item["arm"], item["seed"], item["smoke"]) == (
            ORIGINAL_SHA, ARM, seed, smoke)
    assert fit["protocol"] == fresh.PROTOCOL and resume["protocol"] == fresh.PROTOCOL + "-resume"
    assert fit["gpu"] == (None if smoke else "NVIDIA L4") and fit["frozen_keys_unchanged"] is True
    assert resume["fit_receipt_sha256"] == pilot.digest(fit_path)
    assert resume["exact_resume_verified"] is True and resume["deterministic_branch_excluded_from_fit"] is True
    native, deterministic = (resume[name] for name in (
        "native_reloaded_vs_uninterrupted", "deterministic_interrupted_vs_continuous"))
    assert set(native) == FINGERPRINT_FIELDS and all(type(v) is bool for v in native.values())
    if deterministic is not None:
        assert set(deterministic) == FINGERPRINT_FIELDS and all(type(v) is bool for v in deterministic.values())
    assert all(native.values()) or deterministic is not None and all(deterministic.values())
    ages = list(range(fresh.SMOKE_STEPS + 1)) if smoke else original["checkpoint_steps"]
    assert [row["step"] for row in fit["curve"]] == ages
    batch_labels = fresh.SMOKE_BATCH * pilot.WIDTH if smoke else fresh.BATCH_LABELS
    eval_count = 4 * pilot.WIDTH if smoke else pilot.HELDOUT * pilot.WIDTH
    score_name = "training_only_smoke" if smoke else "validation"
    for cell in fit["curve"]:
        step = cell["step"]
        assert cell["actual_training_labels"] == step * batch_labels
        if not smoke:
            assert cell["training_data_sha256"] == original["trials"][str(seed)]["prefix_by_step"][str(step)]
        verify_aggregates(cell[score_name], eval_count)
    if smoke:
        assert fit["fixed_final_heldout"] is None
    else:
        verify_aggregates(fit["fixed_final_heldout"], eval_count)
    anchor = fresh.SMOKE_RESUME if smoke else original["resume"]["anchor_optimizer_step"]
    assert resume["anchor_step"] == anchor and resume["probe_updates"] == fresh.RESUME_STEPS
    assert next(r["checkpoint_sha256"] for r in fit["curve"] if r["step"] == anchor) == resume["starting_checkpoint_sha256"]
    assert fit["native_continuation"]["step"] == anchor + fresh.RESUME_STEPS
    return folder, fit, resume, {"fit_sha256": pilot.digest(fit_path), "resume_sha256": pilot.digest(resume_path)}


def metrics_diff(before, after):
    assert before.keys() == after.keys()
    return {name: after[name] - value for name, value in before.items()}


def compare_seed(work, reference, treated, seed, smoke):
    lock = fresh.read(work / "manifest.json")
    ref_dir, ref, ref_resume, ref_receipt = verify_fit(reference, lock, seed, smoke)
    new_dir, new, new_resume, new_receipt = verify_fit(treated, lock, seed, smoke)
    binding = new_dir / "lazy-replay.json"
    assert fresh.read(binding) == bind(work, treated, seed, smoke)
    assert ref["torch"] == new["torch"] and ref["parameters"] == new["parameters"]
    assert ref_resume["matched_window_sha256"] == new_resume["matched_window_sha256"]
    score_name = "training_only_smoke" if smoke else "validation"
    ages = []
    for baseline, treatment in zip(ref["curve"], new["curve"], strict=True):
        for key in ("step", "requested_training_labels", "actual_training_labels", "training_data_sha256"):
            assert baseline[key] == treatment[key]
        step = baseline["step"]
        name = f"checkpoint-{step}.pt"
        old_state, old_count = verified_snapshot(ref_dir / name, baseline["checkpoint_sha256"], seed, step)
        new_state, new_count = verified_snapshot(new_dir / name, treatment["checkpoint_sha256"], seed, step)
        assert old_count == new_count
        a, b = baseline[score_name], treatment[score_name]
        ages.append({
            "optimizer_step": step, "training_labels": baseline["actual_training_labels"],
            "reference_checkpoint_sha256": baseline["checkpoint_sha256"],
            "requested_only_checkpoint_sha256": treatment["checkpoint_sha256"],
            "reference_model_tensors_sha256": old_state, "requested_only_model_tensors_sha256": new_state,
            "tensor_count": old_count, "model_tensors_exact": old_state == new_state,
            "panel": {"split": score_name, "reference": a, "requested_only": b,
                      "delta": metrics_diff(a, b), "exact": a == b},
        })
    old_test, new_test = ref["fixed_final_heldout"], new["fixed_final_heldout"]
    target_outcome = None if smoke else {"reference": old_test, "requested_only": new_test,
                                        "delta": metrics_diff(old_test, new_test), "exact": old_test == new_test}
    resume_state_exact = ref["native_continuation"] == new["native_continuation"]
    acceptance = {"all_model_states_exact": all(cell["model_tensors_exact"] for cell in ages),
                  "all_curve_metrics_exact": all(cell["panel"]["exact"] for cell in ages),
                  "test_metrics_exact": None if smoke else target_outcome["exact"],
                  "both_original_fidelity_gates_passed": True}
    old_time, new_time = (fit["training_seconds_excluding_diagnostics"] for fit in (ref, new))
    assert math.isfinite(old_time) and math.isfinite(new_time) and old_time > 0 and new_time > 0
    return {"seed": seed, "registered_ages": ages, "final_test": target_outcome,
            "decision": acceptance, "same_native_continuation_fingerprint": resume_state_exact,
            "throughput": {"reference_fit_seconds": old_time, "requested_only_fit_seconds": new_time,
                           "fit_speed_ratio": old_time / new_time,
                           "reference_peak_allocated_bytes": ref["peak_allocated_bytes"],
                           "requested_only_peak_allocated_bytes": new["peak_allocated_bytes"]},
            "reference_receipts": ref_receipt,
            "requested_only_receipts": {**new_receipt, "lazy_replay_sha256": pilot.digest(binding)}}


def compare(work, history, reference, treated, result, replay_array):
    stamp = preflight(work, history)
    jobs, job_sha = require_all_jobs(replay_array)
    assert reference.resolve() == (work.parent / REFERENCE_STAGE / "rows").resolve()
    assert reference.resolve() != treated.resolve() and treated.resolve() == (work / "rows").resolve()
    rows = {seed: compare_seed(work, reference, treated, seed, smoke=False) for seed in fresh.SEEDS}
    exact = all(all(row["decision"].values()) for row in rows.values())
    fresh.save_receipt(result, {"protocol": PROTOCOL + "-comparison", "manifest_sha256": pilot.digest(stamp),
                               "scheduling_sha256": job_sha, "jobs": jobs, "all_three_pairs_exact": exact,
                               "fixed_labels": fresh.STEPS[-1] * fresh.BATCH_LABELS, "paired_results": rows})


def fixture(work, history, corpus, result):
    preflight(work, history)
    seed = fresh.SEEDS[0]
    from unittest.mock import patch

    fields = "JobID|State|ExitCode|ElapsedRaw|Account|AllocTRES\n"
    cases = [f"{REFERENCE_ARRAY}_{idx}" for idx in REFERENCE_INDICES] + [f"99999999_{i}" for i in range(3)]
    accounting = fields + "\n".join(f"{job}|COMPLETED|0:0|167|uf-sps|gres/gpu:l4=1" for job in cases)
    with patch(__name__ + ".check_output", return_value=accounting):
        verified_jobs, job_sha = require_all_jobs("99999999")
        assert len(verified_jobs) == 3 and job_sha == digest_str(accounting)
    for bad in (accounting.rsplit("\n", 1)[0], accounting.replace("COMPLETED", "RUNNING", 1)):
        with patch(__name__ + ".check_output", return_value=bad):
            try:
                require_all_jobs("99999999")
            except AssertionError:
                pass
            else:
                raise AssertionError("an unfinished scheduler receipt passed the seal")
    with TemporaryDirectory(prefix="lazy-smoke-", dir=work) as tmp:
        scratch = Path(tmp)
        reference = scratch / "reference"
        treated = scratch / "rows"
        fresh.train(work, history, corpus, reference, ARM, seed, smoke=True)
        fresh.verify_resume(work, history, corpus, reference, ARM, seed, smoke=True)
        replay("fit", work, history, corpus, treated, seed, smoke=True)
        replay("resume", work, history, corpus, treated, seed, smoke=True)
        checked = compare_seed(work, reference, treated, seed, smoke=True)
        assert all(value for value in checked["decision"].values() if value is not None)
        assert checked["same_native_continuation_fingerprint"] and checked["final_test"] is None
        one = torch.tensor([1.0, 2.0])
        assert model_bytes({"x": one.clone()}) == model_bytes({"x": one})
        assert model_bytes({"x": one.reshape(2, 1)}) != model_bytes({"x": one})
        assert model_bytes({"x": one + 1}) != model_bytes({"x": one})
        assert model_bytes({"x": one}) != model_bytes({"y": one})
        assert bool(metrics_diff({"nll": 0.5}, {"nll": 1.0})["nll"])
        name = reference / f"{seed}-{ARM}" / "checkpoint-0.pt"
        with name.open("ab") as handle:
            handle.write(b"fixture-only corruption")
        try:
            compare_seed(work, reference, treated, seed, smoke=True)
        except AssertionError as error:
            assert str(error) == name.name
        else:
            raise AssertionError("a corrupted checkpoint passed verification")
    fresh.save_receipt(result, {"protocol": PROTOCOL + "-cpu-fixture",
                               "manifest_sha256": pilot.digest(work / "lazy-manifest.json"),
                               "sealed_test_unused": True, "changed_tensor_and_metadata_detected": True,
                               "corrupted_checkpoint_rejected": True, "incomplete_scheduler_rejected": True,
                               "matched_local_replay": checked})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "resume", "compare", "fixture"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--replay-array-id")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--seed", type=int, choices=fresh.SEEDS)
    args = parser.parse_args()
    if args.phase == "freeze":
        destination = args.work / "lazy-manifest.json"
        assert not destination.exists()
        pilot.save(destination, lock_for(args.work, args.history))
    elif args.phase == "fixture":
        fixture(args.work, args.history, args.corpus, args.result)
    elif args.phase == "compare":
        compare(args.work, args.history, args.reference, args.output, args.result, args.replay_array_id)
    else:
        replay(args.phase, args.work, args.history, args.corpus, args.output, args.seed, smoke=False)
