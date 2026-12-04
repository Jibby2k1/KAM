"""Diagnose six exact-restored native step pairs without changing their computation."""

from argparse import ArgumentParser
from pathlib import Path
import os
from time import perf_counter

import torch

import native_contract as native
import verify_live_token_restart as commissioning
import verify_native_restart_canary as original


STUDY = "kam-live-token-age256-native-step-diagnostic-v2"
ORIGINAL = "43d3c6879900846a3ee28a408c3aca12a81fbb4bab52c20ddc2db5ccc0baeee9"
FAILED_V1_JOB = "54148167"
SCALARS = ("ce", "kl", "combined_loss", "clip_norm")
ADAM = ("step", "exp_avg", "exp_avg_sq")
METRICS = (*SCALARS, "adapter", *ADAM)
DTYPES = {torch.float32: (torch.int32, 32), torch.bfloat16: (torch.int16, 16)}
require = commissioning.require


def present_bits(tensor):
    integer, bits = DTYPES[tensor.dtype]
    words = tensor.detach().reshape(-1).contiguous().view(integer)
    return words, bits


def monotonic_words(words, bits):
    """Monotonic integer encoding merging the two signed-zero representations."""
    sign = 1 << (bits - 1)
    magnitude = words.to(torch.int64).bitwise_and(sign - 1)
    return torch.where(words < 0, sign - magnitude, sign + magnitude)


def tensor_difference(first, second):
    require(all(isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in DTYPES
                and x.numel() > 0 and bool(torch.isfinite(x).all()) for x in (first, second)),
            "V2 received a tensor outside the original finite CPU result representation")
    if first.shape != second.shape or first.dtype != second.dtype:
        return {"tensors_checked": 1, "tensors_differing": 1, "tensors_with_incompatible_representation": 1,
                "words_compared": 0, "words_differing": 0, "max_abs_difference_compatible": None,
                "max_ulp_difference_compatible": None}
    a, bits = present_bits(first)
    b, _ = present_bits(second)
    mismatched = a != b
    discrepancies = int(mismatched.sum())
    max_abs, max_ulp = 0., 0
    if discrepancies:
        old, new = (word.detach().reshape(-1)[mismatched].double() for word in (first, second))
        max_abs = float((old - new).abs().amax())
        max_ulp = int((monotonic_words(a[mismatched], bits) - monotonic_words(b[mismatched], bits)).abs().amax())
    return {"tensors_checked": 1, "tensors_differing": int(discrepancies > 0), "tensors_with_incompatible_representation": 0,
            "words_compared": first.numel(), "words_differing": discrepancies,
            "max_abs_difference_compatible": max_abs, "max_ulp_difference_compatible": max_ulp}


def summarize(rows):
    rows = tuple(rows)
    require(bool(rows), "V2 metric summary lost its tensor inventory")
    result = {key: sum(row[key] for row in rows) for key in (
        "tensors_checked", "tensors_differing", "tensors_with_incompatible_representation", "words_compared", "words_differing")}
    for key in ("max_abs_difference_compatible", "max_ulp_difference_compatible"):
        result[key] = max((row[key] for row in rows if row[key] is not None), default=None)
    result["all_words_equal"] = result["tensors_differing"] == 0
    return result


def fit_diagnostics(a, b, *, layout):
    require(len(a.losses) == len(b.losses) == len(SCALARS), "the original scalar inventory differs")
    names = tuple(name for name, _ in layout)
    require(tuple(a.adapter) == tuple(b.adapter) == names
            and commissioning.exact_keys(a.optimizer["state"], range(len(names)))
            and commissioning.exact_keys(b.optimizer["state"], range(len(names))),
            "the original post-update parameter or optimizer inventory differs")
    values = {name: summarize([tensor_difference(left, right)]) for name, left, right in zip(
        SCALARS, a.losses, b.losses, strict=True)}
    values["adapter"] = summarize(tensor_difference(a.adapter[name], b.adapter[name]) for name in names)
    for kind in ADAM:
        values[kind] = summarize(tensor_difference(a.optimizer["state"][index][kind], b.optimizer["state"][index][kind])
                                 for index in range(len(names)))
    groups = commissioning.equal_tree(a.optimizer["param_groups"], b.optimizer["param_groups"])
    if any(not values[name]["all_words_equal"] for name in SCALARS[:3]):
        first_split = "forward_loss_scalars"
    elif not values["clip_norm"]["all_words_equal"]:
        first_split = "gradient_clip_scalar"
    elif not all(summary["all_words_equal"] for summary in values.values()) or not groups:
        first_split = "post_update_parameters_or_optimizer"
    else:
        first_split = "exact"
    exact = first_split == "exact"
    require(exact == (all(original.same_words(x, y) for x, y in zip(a.losses, b.losses, strict=True))
                      and original.same_adapter(a.adapter, b.adapter) and original.same_optimizer(a.optimizer, b.optimizer)),
            "V2 diagnostic accidentally changed the native strict equality rule")
    return {"strict_pair_exact": exact, "first_observed_difference_stage": first_split,
            "optimizer_group_metadata_exact": groups, "metrics": values}


def roster_diagnostics(states):
    require(commissioning.exact_keys(states, (f"{seed}-{arm}" for seed, arm in commissioning.FITS)),
            "a completed V2 diagnostic requires every fixed model state")
    exact_count = sum(row["strict_pair_exact"] for row in states.values())
    return {
        "diagnosis_complete": True, "strict_exact_pairs": exact_count,
        "strict_technical_gate_passed": exact_count == len(states),
        "technical_status": "strict_exact_replay_passed" if exact_count == len(states) else "strict_exact_replay_failed",
        "original_failed_attempt_retained": True,
        "per_fixed_state": states,
        "across_all_states": {name: summarize(row["metrics"][name] for row in states.values()) for name in METRICS},
    }


def run(args):
    torch.set_num_threads(1)
    job = os.environ.get("SLURM_JOB_ID", "")
    require(native.JOB.fullmatch(job) is not None and job != FAILED_V1_JOB,
            "the comparison needs a separately registered one-GPU scheduler task")
    commissioning.read_bytes(Path(original.__file__), ORIGINAL)
    archives = original.authenticate(args)

    from run_native_forward import approved_imports, native_precision

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact registered single RTX runtime differs")

    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import KL, LiveTokenStack, fingerprint
    from kam_shared_teacher_prefix import reuse_prefix
    from run_fit_probe import verify_registered_model
    from train_kam_adapter_preservation import losses
    from train_kam_pretrained import BATCHES, LENGTH, batch

    require(KL == original.KL_WEIGHT and tuple(BATCHES) == original.MICROBATCH and LENGTH + 1 == original.BATCH_SHAPE[1],
            "archived batch or objective constants differ")
    started = perf_counter()
    require(verify_registered_model(args.root, [fit.identity for fit in archives]) == (
        native.MODEL, native.REVISION, commissioning.GPU), "the original frozen backbone identity differs")
    model, _ = load_registered_model(args.root)
    require(not model.training and tuple(layers_for(model)) == commissioning.LAYERS
            and all(not param.requires_grad for param in model.parameters()),
            "the original frozen native model or adapter placement differs")

    device = torch.device("cuda:0")
    tape, tape_hash = original.packed_batch(batch, device)
    layout = commissioning.parameters()

    def rng_words():
        return torch.get_rng_state().clone(), torch.cuda.get_rng_state(device).cpu().clone()

    flags = {"deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
             "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
             "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
             "flash_sdpa_allowed": torch.backends.cuda.flash_sdp_enabled(),
             "mem_efficient_sdpa_allowed": torch.backends.cuda.mem_efficient_sdp_enabled(),
             "math_sdpa_allowed": torch.backends.cuda.math_sdp_enabled(),
             "cudnn_sdpa_allowed": torch.backends.cuda.cudnn_sdp_enabled()}
    states = {}
    for fit in archives:
        a, a_rng = original.exact_restore_and_step(
            fit, tape, model, LiveTokenStack, losses, reuse_prefix, fingerprint, layout, 0,
            device=device, rng_setup=torch.manual_seed, rng_words=rng_words, last_layer=commissioning.LAYERS[0])
        b, b_rng = original.exact_restore_and_step(
            fit, tape, model, LiveTokenStack, losses, reuse_prefix, fingerprint, layout, 1,
            device=device, rng_setup=torch.manual_seed, rng_words=rng_words, last_layer=commissioning.LAYERS[0])
        require(len(a_rng) == len(b_rng) == 2 and all(
            not original.same_words(x, y) for x, y in zip(a_rng, b_rng, strict=True)),
            "the replica probes did not start with different CPU and CUDA default RNG states")
        states[f"{fit.seed}-{fit.arm}"] = fit_diagnostics(a, b, layout=layout)
        del a, b, a_rng, b_rng
    require(native_precision() == native.REFERENCE_PRECISION and torch.equal(tape.cpu(), original.invented_words()),
            "runtime precision or fixed invented batch drifted")
    elapsed = perf_counter() - started
    return {
        "study": STUDY, "job_id": job, "baseline_failed_attempt_job": FAILED_V1_JOB, "original_runner_sha256": ORIGINAL,
        "restart_age": commissioning.AGE, "cpu_commissioning_sha256": original.CPU_AUDIT,
        "fit_authority_sha256": commissioning.AUTHORITY,
        "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "runtime_source_sha256": original.RUNTIME_SOURCE,
        "native_precision": native.REFERENCE_PRECISION, "runtime_dispatch_flags": flags,
        "executed_kernel_identity_observed": False, "fit_count": len(archives), "replicas_per_fit": 2,
        "temporary_optimizer_updates": 2 * len(archives), "invented_batch_shape": list(original.BATCH_SHAPE),
        "invented_batch_int64_sha256": tape_hash, "kl_phase_tested": original.KL_PHASE,
        "restored_terminal_lr_bits": commissioning.bytes64(commissioning.TERMINAL_LR).hex(),
        "archive_and_cpu_pins_reproduced": True, "native_initial_parameter_and_moment_words_exact": True,
        "different_default_rng_states_with_no_consumption_on_tested_step": True,
        "historical_rng_words_recovered": False, "historical_optimizer_identity_independently_attested": False,
        "real_corpus_or_benchmark_read": False, "training_continuation_run": False,
        "updated_checkpoints_or_score_words_exported": False,
        "distance_definition": "absolute represented-value difference and sign-ordered native ULP distance per compatible tensor",
        "signed_zero_compares_bitwise_different_with_zero_ulp": True,
        "elapsed_verification_and_native_seconds": elapsed, "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
        **roster_diagnostics(states),
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ("stage", "fit-authority", "cpu-audit", "work", "root", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
        print(commissioning.write_receipt(args.out, result), result["technical_status"])
    except ValueError as error:
        parser.exit(1, f"Native restart diagnostic stopped before complete measurement: {error}\n")
    except Exception as error:
        parser.exit(1, f"Native restart diagnostic stopped before complete measurement ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
