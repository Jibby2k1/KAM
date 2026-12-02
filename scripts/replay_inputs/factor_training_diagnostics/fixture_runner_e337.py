"""Generated-only architecture, operand, custody and reducer smoke tests."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from run_e337 import (generate_features, hash_file, independent_timing_models, old_audit, parent_sources,
                      positive_canary, require)
from telemetry_e337 import collect, development_panel, infer


def rejects(action, message):
    try:
        action()
    except (ValueError, RuntimeError, OSError) as error:
        require(message in str(error), "fixture_wrong_rejection")
    else:
        raise AssertionError("generated malformed input was accepted")


def test_generated_reloads(lock, source, reader, assess, cfg, prior, module, plan, space):
    support = reader.small_balanced_support(cfg, space)
    tape = source._new_tape(cfg, module, space["development"], "e337-fixture-local-reload",
                            lock["canary_seed"] + 7, 24, **cfg["fit_law"], role="development")
    panels, roles = development_panel(source, cfg, space, lock)
    generated = {}
    with TemporaryDirectory() as output:
        for index, arch in enumerate(cfg["architectures"]):
            folder = Path(output) / arch
            folder.mkdir()
            seed = lock["canary_seed"] + 12 + index
            model = prior.model(plan, seed, arch, "cpu").eval().requires_grad_(False)
            weight = prior.weight_pin(model)
            file = folder / "checkpoint-0.pt"
            # The only model files used by this fixture originate here.
            binding = {"seed": seed, "architecture": arch, "fixture_generated_only": True}
            torch.save({"binding": {**binding, "age": 0}, "model": model.state_dict()}, file)
            metric, _ = reader.score_features(prior, module, plan, model, tape, "cpu")
            baseline = {"development": metric, "fixed_balanced_support": reader.support_record(model, module, support, "cpu"),
                        "model_file_sha256": hash_file(file), "model_tensor_sha256": weight}
            record = {"root": folder, "terminal": {"binding": binding, "stages": {"0": baseline}}}
            loaded = assess.load(prior, plan, seed, arch, record, 0, "cpu")
            require(old_audit(prior, plan, reader, loaded, module, tape, support, "cpu", baseline, lock) == 0,
                    "generated_stage_original_endpoint_not_exact")
            wrong_score = deepcopy(baseline)
            wrong_score["development"]["representation"]["teacher_representation_r2"] += 1e-9
            rejects(lambda: old_audit(prior, plan, reader, loaded, module, tape, support, "cpu", wrong_score, lock),
                    "exact_development_endpoint")
            wrong_support = deepcopy(baseline)
            wrong_support["fixed_balanced_support"]["product_energy_masks_3_12"][0] += 2 * lock["support_abs_tolerance"]
            rejects(lambda: old_audit(prior, plan, reader, loaded, module, tape, support, "cpu", wrong_support, lock),
                    "original_balanced_support")
            mistaken_seal = deepcopy(record)
            mistaken_seal["terminal"]["stages"]["0"]["model_tensor_sha256"] = "0" * 64
            rejects(lambda: assess.load(prior, plan, seed, arch, mistaken_seal, 0, "cpu"), "tensor digest mismatch")
            initial_case = prior.weight_pin(loaded)
            # The all-zero historical scalar record has a real raw head and
            # encoder state, but the signed normalized feature must be zero.
            gray = torch.tensor([(*cue, 6, 6, 6, 6, 11) for cue in source.CUES], dtype=torch.long)[None]
            small = collect(loaded, module, reader, gray, "cpu", lock, verify_replay=True)
            require(small["pre_head_32"].shape == (1, 16, 32) and small["raw_4"].shape == (1, 16, 4)
                    and bool((small["normalized_4"] == 0).all()) and bool((small["raw_4"] != 0).any()),
                    "zero_direction_guard_or_padding_failed")
            summary, errors, denom = generate_features(loaded, source, reader, module, panels, "cpu", lock)
            expected = 1.0
            require(summary["surfaces"]["oracle_teacher_features"]["joint_r2"]["raw_identity"] == expected and
                    np.min(denom.mean(0)) > 0 and prior.weight_pin(loaded) == initial_case == weight,
                    "real_three_surface_generated_replay_failed")
            train_like_five = [errors] * 5
            repeated = infer(train_like_five, denom, lock)
            require(set(repeated) == {"0", "1"} and all(all(
                        np.isfinite(t["fixed_seed_interval_95"]).all() for t in v.values())
                        for v in repeated.values()), "grouped_inference_fixture_incomplete")
            # The amplified positive control has exact equal ratios in every
            # grouped draw, despite nonuniform teacher group energy.
            ideal = deepcopy(errors)
            ideal["normalized_4"]["raw_identity"] = 0.25 * denom
            ideal["normalized_4"]["positive_diagonal"] = 0.0625 * denom
            b = infer([ideal] * 5, denom, lock)
            for results in b.values():
                one = results["positive_diagonal_over_identity"]
                require(np.allclose(one["fixed_seed_interval_95"], [0.1875, 0.1875], rtol=0, atol=1e-13)
                        and one["practically_substantial"] is True, "crossed_pairing_exact_control_failed")
            generated[arch] = {"source_counts_fixed": True, "scope_unchanged": True,
                               "exact_archive_style_file_reload": True,
                               "malformed_old_scores_support_and_tensor_refused": True,
                               "three_observer_surfaces": True, "empty_direction_exact_guard": True,
                               "pair_bootstrap_exact_control": True}
    return generated, roles


def main():
    lock, source, reader, assess, _, cfg, prior, module, plan = parent_sources()
    runtime = prior.runtime(plan, "cpu")
    space, geometry = source.geometry(cfg)
    verified, roles = test_generated_reloads(lock, source, reader, assess, cfg, prior, module, plan, space)
    manifest = "a" * 64
    canary = independent_timing_models(cfg, prior, plan, source, reader, module, space, geometry,
                                       lock, "cpu", manifest)
    canary["runtime"] = runtime
    require(roles == canary["probe_roles"] and canary["passes_physical_resource_gate"] is False,
            "nonphysical_runner_qualified_or_changed")
    with TemporaryDirectory() as output:
        path = Path(output) / "canary.json"
        raw = prior.seal(path, canary)
        rejects(lambda: positive_canary(path, raw, lock, manifest, runtime, cfg["architectures"], geometry),
                "physical_admission_not_authenticated")
    # Time of the local CPU fixture carries no GPU inference authority and is
    # intentionally omitted from the immutable test receipt.
    print(json.dumps({"study": lock["study"], "runtime": runtime, "fixture_by_architecture": verified,
                      "e337_roles": roles, "native_resource_admission_exercised_physically": False,
                      "cpu_receipt_denied_as_physical_canary": True,
                      "trained_input_checkpoints_read": 0, "closed_held_locks_read": 0},
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
