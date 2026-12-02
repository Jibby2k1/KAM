"""Read-only telemetry of a development-closed E320 run, with no held entry point."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import torch

from telemetry_e337 import collect, cases_summary, development_panel, infer, joined_surfaces, require


HERE = Path(__file__).resolve().parent
PARENT = HERE / "parent_e320"
MANIFEST = "E337_STAGE.sha256"
RESULT = "development-telemetry.safe.json"
GENERATED = "generated-physical-admission.safe.json"
HEX = re.compile(r"[0-9a-f]{64}\Z")
E320_INHERITED = (
    "LOCK_E320.json", "PROSPECTIVE_E320.md", "assess_e320.py", "run_e320.py",
    "reader_e320.py", "source_e320.py", "parent_e290/E290_STAGE.sha256",
)


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def read_pinned(path, pin):
    require(type(pin) is str and HEX.fullmatch(pin) and path.is_file() and not path.is_symlink(),
            "untrusted_pinned_file")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "artifact_pin_changed")
    return json.loads(raw)


def manifest_files(folder, name, want):
    raw = folder.joinpath(name).read_bytes()
    require(type(want) is str and HEX.fullmatch(want) and sha256(raw).hexdigest() == want, "manifest_pin_changed")
    records = {}
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split(maxsplit=1)
        p = folder / name
        require(HEX.fullmatch(pin) and name not in records and name == Path(name).as_posix()
                and not Path(name).is_absolute() and ".." not in Path(name).parts and p.resolve().is_relative_to(folder),
                "malformed_or_unsafe_source_manifest")
        records[name] = pin
    return records


def verify_stage(stage_pin):
    checks = manifest_files(HERE, MANIFEST, stage_pin)
    expected = {"LOCK_E337.json", "PROSPECTIVE_E337.md", "run_e337.py", "telemetry_e337.py",
                "parent_e320/E320_STAGE.sha256"} | {"parent_e320/" + n for n in E320_INHERITED}
    require(expected.issubset(checks), "incomplete_E337_stage")
    for name, pin in checks.items():
        p = HERE / name
        require(p.is_file() and not p.is_symlink() and hash_file(p) == pin, "stage_member_changed")
    return checks


def parent_sources():
    lock = json.loads(HERE.joinpath("LOCK_E337.json").read_bytes())
    require(hash_file(HERE / "PROSPECTIVE_E337.md") == lock["protocol_sha256"], "E337_prospective_pin_changed")
    old = manifest_files(PARENT, "E320_STAGE.sha256", lock["E320_stage_pin"])
    require(all(hash_file(PARENT / name) == old[name] for name in E320_INHERITED), "inherited_E320_source_changed")
    sys.path.insert(0, str(PARENT))
    source = import_module("source_e320")
    reader = import_module("reader_e320")
    assess = import_module("assess_e320")
    train = import_module("run_e320")
    require(all(Path(p.__file__).resolve().parent == PARENT for p in (source, reader, assess, train)),
            "wrong_E320_runtime_import")
    cfg, prior, module, plan = source.source_authority()
    require((lock["batch_episodes"], lock["episode_length"], lock["age_count"], lock["fit_count"]) ==
            (cfg["batch_episodes"], cfg["episode_length"], len(cfg["checkpoint_ages"]), len(train.roster(cfg))),
            "frozen_replay_roster_or_shape_changed")
    return lock, source, reader, assess, train, cfg, prior, module, plan


def limited(start, prior, device, lock):
    memory = prior.memory(device)
    require(perf_counter()-start <= lock["resource"]["application_s_max"] and
            max(memory.values()) <= lock["resource"]["max_cuda_bytes"], "E337_resource_cap_exceeded")


def old_audit(prior, plan, reader, model, module, development, support, device, baseline, lock):
    expected, _ = reader.score_features(prior, module, plan, model, development, device)
    # This includes the signed teacher R², per-coordinate errors, all four
    # windows of adapted/prior-only readout, and their absolute denominators.
    require(expected == baseline["development"], "E320_exact_development_endpoint_replay_failed")
    observed = reader.support_record(model, module, support, device)
    reference = baseline["fixed_balanced_support"]
    require(set(observed) == set(reference) and reference["development_directions_only"] is True and
            reference["bare_rows"] == observed["bare_rows"] == 288, "E320_original_support_roster_changed")
    errors = [abs(x-y) for name in ("product_energy_masks_3_12", "teacher_cross_covariance_Frobenius_block_1_2")
              for x, y in zip(observed[name], reference[name], strict=True)]
    require(len(errors) == 4 and all(isfinite(x) and x <= lock["support_abs_tolerance"] for x in errors),
            "E320_original_balanced_support_replay_failed")
    return max(errors)


def generate_features(model, source, reader, module, panels, device, lock):
    cal, ev = [joined_surfaces(collect(model, module, reader, panel, device, lock, verify_replay=True),
                               source, module, panel) for panel in panels]
    return cases_summary(cal, ev)


def independent_timing_models(cfg, prior, plan, source, reader, module, space, geometry, lock, device, manifest_pin):
    began = perf_counter()
    seed = lock["canary_seed"]
    panels, roles = development_panel(source, cfg, space, lock)
    # Use independent coordinates and response draws on the authentic shape.
    tape = source._new_tape(cfg, module, space["development"], "generated-E337-physical-only",
                            seed, cfg["development"]["episodes"], **cfg["fit_law"], role="development")
    support = reader.small_balanced_support(cfg, space)
    outcome = {}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for arch in cfg["architectures"]:
        model = prior.model(plan, seed, arch, device).eval().requires_grad_(False)
        baseline, _ = reader.score_features(prior, module, plan, model, tape, device)
        s = reader.support_record(model, module, support, device)
        previous = prior.weight_pin(model)
        baseline = {"development": baseline, "fixed_balanced_support": s}
        replays = []
        new = []
        events = []
        for step in range(3):
            error, one, gpu = prior.clocks(device, lambda: old_audit(
                prior, plan, reader, model, module, tape, support, device, baseline, lock))
            probe, two, _ = prior.clocks(device, lambda: generate_features(
                model, source, reader, module, panels, device, lock))
            require(error == 0 and one > 0 and two > 0 and
                    probe[0]["surfaces"]["oracle_teacher_features"]["joint_r2"]["raw_identity"] == 1 and
                    prior.weight_pin(model) == previous, "independent_canary_parity_failed")
            if step:
                replays.append(one)
                new.append(two)
                events.append(gpu)
        outcome[arch] = {"old_endpoint_exact": True, "instrumented_norm_bits_exact": True,
                         "original_weight_bits_unchanged": True, "old_replay_warmed_wall_s": replays,
                         "new_three_views_and_cpu_reduction_warmed_wall_s": new, "old_cuda_bracket_s": events}
        del model
        limited(began, prior, device, lock)
    elapsed = perf_counter()-began
    resource = lock["resource"]
    timing = max(max(o["old_replay_warmed_wall_s"])+max(o["new_three_views_and_cpu_reduction_warmed_wall_s"])
                 for o in outcome.values())
    projected = (elapsed + resource["closeout_s"] + lock["fit_count"]*lock["age_count"] *
                 (resource["projection_multiplier"]*timing + resource["per_snapshot_extra_s"]))
    memory = prior.memory(device)
    return {"study": lock["study"], "stage_manifest_sha256": manifest_pin, "device": device,
            "generated_only": True, "generated_architectures": outcome, "independent_tape_source_sha256": tape.receipt["x_sha256"],
            "geometry": geometry, "probe_roles": roles, "artifacts_read": "no_outer_checkpoint_or_closed_roles",
            "forecast_total_application_s": projected, "observed_cuda_peak": memory,
            "passes_physical_resource_gate": bool(device == "cuda" and projected <= resource["projected_s_max"]
                                                  and max(memory.values()) <= resource["max_cuda_bytes"])}


def positive_canary(path, pin, lock, stage_pin, runtime, arches, geometry):
    admission = read_pinned(path, pin)
    require(admission["study"] == lock["study"] and admission["stage_manifest_sha256"] == stage_pin and
            admission["runtime"] == runtime and admission["device"] == "cuda" and
            admission["generated_only"] is True and admission["passes_physical_resource_gate"] is True and
            admission["geometry"] == geometry and
            set(admission["generated_architectures"]) == set(arches) and
            0 < admission["forecast_total_application_s"] <= lock["resource"]["projected_s_max"] and
            set(admission["observed_cuda_peak"]) == {"allocated_bytes", "reserved_bytes"} and
            0 < min(admission["observed_cuda_peak"].values()) <= max(admission["observed_cuda_peak"].values()) <=
            lock["resource"]["max_cuda_bytes"] and all(
                q["old_endpoint_exact"] is True and q["instrumented_norm_bits_exact"] is True and
                q["original_weight_bits_unchanged"] is True and
                all(len(q[k]) == 2 and all(isfinite(x) and x > 0 for x in q[k])
                    for k in ("old_replay_warmed_wall_s", "new_three_views_and_cpu_reduction_warmed_wall_s",
                              "old_cuda_bracket_s")) for q in admission["generated_architectures"].values()),
            "E337_generated_physical_admission_not_authenticated")
    return admission


def snapshot_rows(roster, ages, rows):
    for key in roster:
        seed, arch, objective = key
        row = rows[key]
        for age in ages:
            yield (seed, arch, objective), age, row, row["terminal"]["stages"][str(age)]


def replay(args, lock, source, reader, assess, train, cfg, prior, module, plan, space, geometry, runtime):
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    gate = positive_canary(args.physical_canary, args.physical_canary_sha256, lock, args.stage_pin, runtime,
                           cfg["architectures"], geometry)
    development = read_pinned(args.e320_development, lock["E320_development_pin"])
    original_canary_pin = development["canary_sha256"]
    require(args.e320_canary.is_file() and not args.e320_canary.is_symlink() and
            hash_file(args.e320_canary) == original_canary_pin, "E320_original_canary_pin_changed")
    c = train.use_canary(cfg, plan, prior, args.e320_canary, original_canary_pin, geometry)
    require(runtime == c["runtime"] and development["all_30_complete"] is True and
            development["decision"]["release"] is False and development["E320_held_generated"] is False and
            development["E290_original_held_generated_or_read"] is False, "original_closed_development_scope_changed")
    require(args.fits.is_dir() and not args.fits.is_symlink(), "untrusted_fit_root")
    for i in range(lock["fit_count"]):
        folder = args.fits / f"cell-{i:02d}"
        expect = ["terminal.json"]+[f"checkpoint-{a}.pt" for a in cfg["checkpoint_ages"]]
        require(folder.is_dir() and not folder.is_symlink() and all(
            (folder / member).is_file() and not (folder / member).is_symlink() for member in expect),
            "untrusted_cell_file_or_scope")
    rows, derived = assess.final_report(cfg, prior, plan, c, original_canary_pin, args.fits)
    require(derived == development, "original_complete_development_seal_failed_exact_reconstruction")
    tape = source.development_tape(cfg, module, space)
    require(tape.receipt == c["source"]["development"], "E320_original_development_source_changed")
    old_support = reader.small_balanced_support(cfg, space)
    roster = train.roster(cfg)
    snapshots = list(snapshot_rows(roster, cfg["checkpoint_ages"], rows))
    require(len(snapshots) == lock["fit_count"]*lock["age_count"], "snapshot_replay_count_changed")
    largest_error = 0.
    for (seed, arch, _), age, row, old in snapshots:
        model = assess.load(prior, plan, seed, arch, row, age, "cuda")
        largest_error = max(largest_error, old_audit(
            prior, plan, reader, model, module, tape, old_support, "cuda", old, lock))
        require(prior.weight_pin(model) == old["model_tensor_sha256"], "old_audit_modified_model_state")
        del model
        limited(started, prior, "cuda", lock)
    # This is deliberately after the entire original 120-snapshot replay.
    panels, study_source = development_panel(source, cfg, space, lock)
    require(study_source == gate["probe_roles"], "actual_probe_roster_different_from_physically_admitted_source")
    by_fit, retained, common_denom = {}, {}, None
    for (seed, arch, objective), age, row, old in snapshots:
        model = assess.load(prior, plan, seed, arch, row, age, "cuda")
        values, losses, denom = generate_features(model, source, reader, module, panels, "cuda", lock)
        require(prior.weight_pin(model) == old["model_tensor_sha256"], "probe_forward_modified_model_state")
        del model
        place = by_fit.setdefault(f"{seed}/{arch}/{objective}", {})
        place[str(age)] = {**values, "old_observational_gradient_norms": old["observational_gradient_norms"]}
        if age == cfg["fit_updates"] and objective == "teacher":
            retained[seed, arch] = losses
            if common_denom is None:
                common_denom = denom
            require(np.array_equal(denom, common_denom), "unmatched_teacher_bootstrap_denominator")
        limited(started, prior, "cuda", lock)
    intervals = {arch: infer([retained[seed, arch] for seed in cfg["seeds"]], common_denom, lock)
                 for arch in cfg["architectures"]}
    limited(started, prior, "cuda", lock)
    return {"study": lock["study"], "stage_manifest_sha256": args.stage_pin,
            "physical_canary_sha256": args.physical_canary_sha256, "original_E320_development_sha256": lock["E320_development_pin"],
            "status": "completed_development_only", "runtime": runtime, "source": study_source,
            "all_exact_original_development_endpoint_replays": len(snapshots),
            "max_original_balanced_support_abs_difference": largest_error,
            "all_120_original_model_tensor_digests_rebound_twice": True,
            "original_release_decision_retained": False, "held_roles_read_or_generated": False,
            "raw_activations_or_direction_rows_written": False, "by_fit": by_fit, "final_teacher_intervals": intervals,
            "peak_cuda": prior.memory("cuda"), "application_wall_s": perf_counter()-started}


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage-pin", required=True)
    stages = p.add_subparsers(dest="phase", required=True)
    ca = stages.add_parser("canary")
    ca.add_argument("--output", type=Path, required=True)
    replay_p = stages.add_parser("replay")
    replay_p.add_argument("--output", type=Path, required=True)
    replay_p.add_argument("--e320-canary", type=Path, required=True)
    replay_p.add_argument("--e320-development", type=Path, required=True)
    replay_p.add_argument("--fits", type=Path, required=True)
    replay_p.add_argument("--physical-canary", type=Path, required=True)
    replay_p.add_argument("--physical-canary-sha256", required=True)
    replay_p.add_argument("--owner-development-read-only-authorized", action="store_true", required=True)
    args = p.parse_args()
    verify_stage(args.stage_pin)
    lock, source, reader, assess, train, cfg, prior, module, plan = parent_sources()
    runtime = prior.runtime(plan, "cuda")
    space, geometry = source.geometry(cfg)
    require(args.output.parent.is_dir() and not args.output.exists(), "fresh_output_directory_required")
    if args.phase == "canary":
        safe = independent_timing_models(cfg, prior, plan, source, reader, module, space, geometry,
                                         lock, "cuda", args.stage_pin)
        safe["runtime"] = runtime
        args.output.mkdir(mode=0o700)
        print(prior.seal(args.output / GENERATED, safe), flush=True)
        require(safe["passes_physical_resource_gate"], "generated_physical_capacity_gate_failed")
    else:
        safe = replay(args, lock, source, reader, assess, train, cfg, prior, module, plan, space, geometry, runtime)
        args.output.mkdir(mode=0o700)
        print(prior.seal(args.output / RESULT, safe), flush=True)


if __name__ == "__main__":
    main()
