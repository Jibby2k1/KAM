"""Prospective generated-only L4 canary. Creates no fit checkpoint or old held role."""
from argparse import ArgumentParser
import importlib
import os
from pathlib import Path
import sys
from time import perf_counter

from balance_e340 import CounterAudit
from source_e340 import (
    HERE, LOCK_PIN, ancestors, canonical, file_sha, geometry, need, plan,
)
from step_e340 import build_generated_tapes, prepare, train_step


def engine(stage, lock):
    parent = (stage / "parent_e320").resolve()
    # No checkpoint or model parameter file is admitted as a source dependency.
    for row in (parent / "E320_STAGE.sha256").read_text().splitlines():
        pin, name = row.split(maxsplit=1)
        file = (parent / name).resolve()
        need(file.is_relative_to(parent) and file_sha(file) == pin, "pinned_E320_dependency_changed")
    sys.path.insert(0, str(parent))
    source = importlib.import_module("source_e320")
    reader = importlib.import_module("reader_e320")
    need(Path(source.__file__).resolve().parent == Path(reader.__file__).resolve().parent == parent,
         "inherited_module_import_shadowed")
    cfg, prior, module, baseline = source.source_authority()
    need(set(cfg["architectures"]) == set(lock["architectures"])
         and cfg["batch_episodes"] == lock["batch_episodes"] and cfg["episode_length"] == lock["episode_length"]
         and cfg["fit_updates"] == lock["fit_updates"] and cfg["objectives"]["teacher"] == .25,
         "matched_inherited_model_law_changed")
    return source, reader, cfg, prior, module, baseline


def match_optimizer(reader, before, after, named_left, named_right):
    for (_, left), (_, right) in zip(named_left, named_right, strict=True):
        a, b = before.state[left], after.state[right]
        need(a.keys() == b.keys() and all(reader.same_bits(a[k], b[k]) for k in a),
             "instrumentation_changed_native_adamw_state")


def native_parity(reader, prior, module, inherited, spec, arch, batch):
    seed = spec["generated_canary_seed"]
    a, b = (prior.model(inherited, seed, arch, "cuda").train() for _ in range(2))
    oa, ob = (prior.optimize(inherited, model, "cuda") for model in (a, b))
    named_left, named_right = tuple(a.named_parameters()), tuple(b.named_parameters())
    need(prior.weight_pin(a) == prior.weight_pin(b) and not oa.state and not ob.state
         and [name for name, _ in named_left] == [name for name, _ in named_right],
         "matching_canary_initialization_failed")
    for _ in range(2):
        oa.zero_grad(set_to_none=True)
        ob.zero_grad(set_to_none=True)
        target, info = reader.objective(a, *batch, .25, module)
        instrumented = prepare(b, reader.predictor, *batch, module, "native_teacher", spec, audit_offpath=True)
        need(not bool(info.ne(0).any()) and instrumented.audited_prior_unused is True
             and instrumented.offpath_vjp_count == 4 and reader.same_bits(target, instrumented.loss),
             "instrumentation_changed_exact_native_loss")
        target.backward()
        instrumented.loss.backward()
        for (_, pa), (_, pb) in zip(named_left, named_right, strict=True):
            need(pa.grad is not None and pb.grad is not None and reader.same_bits(pa.grad, pb.grad),
                 "instrumentation_changed_a_native_gradient")
        oa.step()
        ob.step()
        need(prior.weight_pin(a) == prior.weight_pin(b), "instrumentation_changed_native_parameter_update")
        match_optimizer(reader, oa, ob, named_left, named_right)

    # Check both arm requests at the same live state. No optimization takes place.
    before = prior.weight_pin(b)
    bal, rev = [prepare(b, reader.predictor, *batch, module, arm, spec, audit_offpath=True)
                for arm in ("balanced", "reversed")]
    need(bal.decision == rev.decision and prior.weight_pin(b) == before,
         "same_state_symmetric_gate_or_observational_path_changed")
    parent_prefix_canary = prior.operational(inherited, b.eval(), *batch[:2])
    return {"exact_native_steps": 2, "native_gradient_model_and_AdamW_bits_equal": True,
            "same_state_candidate_gate_exact": True, "aux_prior_vjp_was_unused": True,
            "inherited_strict_prefix_canary": parent_prefix_canary}


def run(stage, old_safe, output):
    import torch
    spec = plan()
    starting = perf_counter()
    _group, source_receipt = geometry(*ancestors(stage, old_safe, spec), spec)
    need(canonical(source_receipt) == (HERE / "SOURCE_E340.safe.json").read_bytes(), "source_receipt_changed")
    source, reader, cfg, prior, module, inherited = engine(stage, spec)
    rt = prior.runtime(inherited, "cuda")
    tape = build_generated_tapes(source, module, cfg, _group, spec, "generated_canary",
                                 spec["generated_canary_seed"])
    arrays = tuple(v.to("cuda") for v in tape.fields()[:3])
    batch_size = spec["batch_episodes"]
    def batch(update):
        return tuple(v[update * batch_size:(update + 1) * batch_size] for v in arrays)

    admission = spec["admission"]
    warm, timed = (admission[k] for k in ("canary_warm_updates", "canary_timed_updates"))
    cells, exact = {}, {}
    for arch in spec["architectures"]:
        exact[arch] = native_parity(reader, prior, module, inherited, spec, arch, batch(0))
        for arm in spec["arms"]:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            model = prior.model(inherited, spec["generated_canary_seed"], arch, "cuda").train()
            optimizer = prior.optimize(inherited, model, "cuda")
            init = prior.weight_pin(model)
            need(not optimizer.state, "generated_canary_optimizer_not_fresh")
            warm_clock = CounterAudit()
            for update in range(warm):
                train_step(model, reader.predictor, optimizer, batch(update), module, arm, spec, warm_clock)
            torch.cuda.synchronize()
            startup_and_warm = perf_counter() - started
            counted = CounterAudit()

            def optimize_timed():
                offpath = 0
                for update in range(warm, warm + timed):
                    step = train_step(model, reader.predictor, optimizer, batch(update), module, arm, spec, counted)
                    offpath += step.offpath_vjp_count
                return offpath

            vjps, timed_wall, timed_device = prior.clocks("cuda", optimize_timed)
            memory = prior.memory("cuda")
            stats = counted.report()
            need({int(s["step"]) for s in optimizer.state.values()} == {warm + timed}
                 and len(optimizer.state) == len(list(model.parameters()))
                 and all(bool(torch.isfinite(x).all()) for x in model.parameters())
                 and vjps == 3 * timed + stats["actual_update_uses"]["changed_aux_step"],
                 "generated_optimizer_clock_or_offpath_counter_mismatch")
            projected = (startup_and_warm + admission["projection_multiplier"] * timed_wall *
                         spec["fit_updates"] / timed + admission["closeout_seconds"])
            pass_gate = (
                stats["active_fraction"] >= admission["active_fraction_min"]
                and stats["pathology_fallback_fraction"] <= admission["pathology_fallback_fraction_max"]
                and 0 < timed_wall and 0 < timed_device and projected <= admission["max_projection_s"]
                and 0 < memory["allocated_bytes"] <= memory["reserved_bytes"] <= admission["cuda_reserved_bytes_max"]
            )
            cells[f"{arch}/{arm}"] = {
                "initial_model_sha256": init, "tests": stats, "offpath_vjps": vjps, "timed_updates": timed,
                "startup_and_warm_s": startup_and_warm, "timed_wall_s": timed_wall, "timed_device_s": timed_device,
                "projected_training_s": projected, "peak_cuda": memory, "passes": pass_gate,
            }
            del model, optimizer
            need(perf_counter() - starting <= admission["max_application_s"], "generated_whole_application_stop")
        need(len({cells[f"{arch}/{arm}"]["initial_model_sha256"] for arm in spec["arms"]}) == 1,
             "same_seed_training_arm_initialization_differs")
    ready = all(v["passes"] for v in cells.values())
    receipt = {"study": spec["study"], "lock_sha256": LOCK_PIN, "generated_only": True,
               "no_parent_checkpoints_or_held_opened": True, "exact_native_controls": exact,
               "source_receipt_sha256": file_sha(HERE / "SOURCE_E340.safe.json"), "canary_tape": tape.receipt,
               "runtime": rt, "cells": cells, "passes_physical_canary": ready,
               "whole_application_s": perf_counter() - starting}
    with output.open("xb") as f:
        raw = canonical(receipt)
        f.write(raw)
    print(file_sha(output))
    return 0 if ready else 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e337-stage", required=True, type=Path)
    parser.add_argument("--e337-safe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--owner-generated-canary-authorized", required=True, action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        return run(args.e337_stage, args.e337_safe, args.output)
    except (ValueError, OSError, RuntimeError, AssertionError, ImportError):
        raise SystemExit("E340_generated_physical_canary_stopped") from None


if __name__ == "__main__":
    raise SystemExit(main())
