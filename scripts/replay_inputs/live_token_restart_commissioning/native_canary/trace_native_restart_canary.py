"""Trace pre-clip differences of the invented native restart update under two isolated policies."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import stat
from time import perf_counter

# The batch launcher sets this in the process environment before importing PyTorch.
WORKSPACE_AT_IMPORT = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

import torch

import diagnose_native_restart_canary as v2
import native_contract as native
import verify_live_token_restart as commissioning
import verify_native_restart_canary as v1


STUDY = "kam-live-token-age256-native-preclip-trace-v3"
HANDOFF = "kam-live-token-v3-ephemeral-first-forward-hmac"
BASELINE_V2 = "60df0a044e626ac85aa50561d70a2d6995e66769a6ca246c66189c0c44c1cd72"
BASELINE_V2_JOB = "54149096"
V2_SOURCE = "dc549d6b26ba32f931c2b4a60a356ef03887a73b029cb51d6530a5337a63d119"
DETERMINISTIC_ENV = ":4096:8"
FORWARD = v2.SCALARS[:3]
STRICT = ("default", "deterministic")
require = commissioning.require

# Only the specific identifier singled out by the PyTorch guard is eligible for release.
OPERATOR = re.compile(r"(?<!\S)((?:aten::)?[A-Za-z_][A-Za-z0-9_:.]{0,95}) does not have a deterministic implementation")


@dataclass(frozen=True)
class Trace:
    step: v1.StepResult | None
    gradients: tuple | None
    forward: tuple | None
    unsupported: dict | None


def policy(mode):
    expected_env = DETERMINISTIC_ENV if mode == "deterministic" else None
    require(mode in STRICT and WORKSPACE_AT_IMPORT == expected_env
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == expected_env,
            "the phase-specific cuBLAS workspace must be supplied before importing PyTorch")
    if mode == "deterministic":
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def runtime_flags():
    return {"deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "flash_sdpa_allowed": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdpa_allowed": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdpa_allowed": torch.backends.cuda.math_sdp_enabled(),
            "cudnn_sdpa_allowed": torch.backends.cuda.cudnn_sdp_enabled()}


def check_runtime_policy(mode, observed, prior):
    expected = dict(prior)
    if mode == "deterministic":
        expected.update(deterministic_algorithms_enabled=True, cudnn_deterministic=True, cudnn_benchmark=False)
    require(commissioning.equal_tree(observed, expected), "runtime policy drifted from the registered condition")
    if mode == "deterministic":
        require(not torch.is_deterministic_algorithms_warn_only_enabled(), "the deterministic test must raise on a rejected operation")


def deterministic_refusal(error, *, mode, phase):
    if mode != "deterministic" or not isinstance(error, RuntimeError):
        return None
    message = str(error)
    lowered = message.lower()
    if ("does not have a deterministic implementation" in lowered
            or "deterministic behavior was enabled" in lowered
            or "deterministic behaviour was enabled" in lowered):
        match = OPERATOR.search(message)
        code = "pytorch_strict_determinism_rejected_operation"
        operation = match.group(1) if match else None
    elif "no viable backend for scaled_dot_product_attention was found" in lowered or "no available kernel. aborting execution" in lowered:
        code = "backend_unavailable_under_deterministic_condition"
        operation = None
    else:
        return None
    return {"phase": phase, "status": code, "runtime_named_operation": operation}


def gradient_clones(params, layout):
    require(len(params) == len(layout), "the original native parameter roster differs")
    copies = []
    for param, (_name, shape) in zip(params, layout, strict=True):
        grad = param.grad
        require(isinstance(grad, torch.Tensor) and grad.device == param.device and grad.dtype == torch.float32
                and grad.layout == torch.strided and tuple(grad.shape) == shape, "an expected pre-clip parameter gradient is missing or malformed")
        # Capture on the current device. Materialize on the CPU only after the native step.
        copies.append(grad.detach().clone(memory_format=torch.preserve_format))
    return tuple(copies)


def capture_scalars(items):
    require(all(value.shape == () and value.dtype in (torch.float32, torch.bfloat16)
                and bool(torch.isfinite(value)) for value in items), "invented native losses or clip scalar are invalid")
    return tuple(value.detach().cpu().clone() for value in items)


def trace_one_update(model, stack, optimizer, params, packed, reuse_prefix, losses, layout, *, last_layer, mode):
    """Same V1 arithmetic, with an extra device copy after backward and before clipping."""
    stage = "zero_grad"
    forward = grads = None
    try:
        optimizer.zero_grad(set_to_none=True)
        stage = "forward"
        with reuse_prefix(model, stack, last_layer):
            ce, kl = losses(model, stack, packed, v1.KL_WEIGHT, v1.KL_PHASE)
        combined = ce + v1.KL_WEIGHT * kl
        forward = (ce, kl, combined)
        stage = "backward"
        combined.backward()
        stage = "preclip_trace_copy"
        grads = gradient_clones(params, layout)
        stage = "clip"
        clip = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        stage = "fused_adamw"
        optimizer.step()
    except RuntimeError as error:
        restriction = deterministic_refusal(error, mode=mode, phase=stage)
        if restriction is None:
            raise
        return (None, None if grads is None else tuple(v1.cpu_tensor(value) for value in grads),
                None if forward is None else capture_scalars(forward), restriction)
    measured = capture_scalars((*forward, clip))
    require(float(measured[0]) >= 0. and float(measured[-1]) > 0., "invented native update has invalid loss or zero gradient")
    return measured, tuple(v1.cpu_tensor(value) for value in grads), measured[:3], None


def traced_restore(fit, tape, model, stack_type, archived_losses, prefix_reuse, fingerprint, layout, replica, *, device,
                   rng_setup, rng_words, last_layer, mode):
    # Same independent restore and audit sequence as V1. A complete pair requires both original startup guards.
    source = commissioning.load_payload(fit.raw)
    stack = stack_type(model, fit.seed, fit.arm)
    try:
        require(fingerprint(stack.modules.state_dict()) == fit.identity["initial_sha256"],
                "the archived native parameter registration or initialization differs")
        stack.modules.load_state_dict(source["adapter"], strict=True)
        params = list(stack.modules.parameters())
        optimizer = torch.optim.AdamW(params, lr=commissioning.PEAK_LR, weight_decay=.01, fused=True)
        optimizer.load_state_dict(source["optimizer"])
        original, moments = v1.capture_adapter(stack.modules, layout), v1.capture_optimizer(optimizer, layout, commissioning.AGE, device)
        require(v1.same_adapter(original, source["adapter"]) and v1.same_optimizer(moments, source["optimizer"])
                and commissioning.check_adapter(original, layout) == fit.archived_hashes["adapter_fingerprint_sha256"]
                and commissioning.verify_optimizer(moments, layout, original) == fit.archived_hashes["current_adamw_state_fingerprint_sha256"],
                "the GPU restore differs from the exact admitted step-256 parameter or AdamW words")
        rng_setup(v1.RNG_PROBES[replica])
        before = rng_words()
        losses, preclip, forward, unsupported = trace_one_update(
            model, stack, optimizer, params, tape, prefix_reuse, archived_losses, layout, last_layer=last_layer, mode=mode)
        after = rng_words()
        require(all(v1.same_words(a, b) for a, b in zip(before, after, strict=True)),
                "the trace consumed a tested default RNG stream")
        if preclip is not None:
            require(len(preclip) == len(layout) and all(
                    value.device.type == "cpu" and value.dtype == torch.float32 and tuple(value.shape) == shape
                    and value.layout == torch.strided and bool(torch.isfinite(value).all())
                    for value, (_name, shape) in zip(preclip, layout, strict=True)),
                    "pre-clip gradient snapshots have nonfinite words or altered dimensions")

        if losses is None:
            result = None
        else:
            updated = v1.capture_adapter(stack.modules, layout)
            updated_moments = v1.capture_optimizer(optimizer, layout, v1.CANARY_STEP, device)
            require(not v1.same_adapter(original, updated), "the technical trace did not update any adapter words")
            result = v1.StepResult(updated, updated_moments, losses)
        return Trace(result, preclip, forward, unsupported), before
    finally:
        stack.reset()
        stack.close()


def pair_summary(one, two, layout):
    post = v2.fit_diagnostics(one.step, two.step, layout=layout) if one.step is not None and two.step is not None else None
    if one.gradients is None or two.gradients is None:
        preclip = None
    else:
        preclip = v2.summarize(v2.tensor_difference(a, b) for a, b in zip(one.gradients, two.gradients, strict=True))
    if one.forward is None or two.forward is None:
        forward = None
    else:
        forward = {name: v2.summarize([v2.tensor_difference(a, b)]) for name, a, b in zip(FORWARD, one.forward, two.forward, strict=True)}
    passed = post is not None and post["strict_pair_exact"] and preclip is not None and preclip["all_words_equal"]
    return {"strict_pair_exact": passed, "forward_scalars": forward, "preclip_gradients": preclip, "updated_words": post,
            "replica_guard_refusals": [one.unsupported, two.unsupported]}


def summarize_states(states):
    require(commissioning.exact_keys(states, (f"{seed}-{arm}" for seed, arm in commissioning.FITS)), "fixed canary roster is incomplete")
    step_pairs = sum(row["updated_words"] is not None for row in states.values())
    gradient_pairs = [row["preclip_gradients"] for row in states.values() if row["preclip_gradients"] is not None]
    exact = sum(row["strict_pair_exact"] for row in states.values())
    if step_pairs != len(states):
        status = "deterministic_condition_could_not_complete_every_pair"
    elif exact == len(states):
        status = "strict_exact_replay_passed"
    else:
        status = "strict_exact_replay_failed"
    return {"technical_status": status, "strict_technical_gate_passed": exact == len(states),
            "strict_exact_pairs": exact, "complete_post_update_pairs": step_pairs,
            "complete_preclip_gradient_pairs": len(gradient_pairs),
            "across_available_preclip_gradients": v2.summarize(gradient_pairs) if gradient_pairs else None,
            "per_fixed_state": states}


def read_key(path):
    native.owner_dir(path.parent)
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_size == 32 and info.st_nlink == 1, "ephemeral mode comparison key has invalid owner custody")
    return commissioning.read_bytes(path, owner_only=True)[0]


def sealed_forward(forward, key, label):
    if forward is None:
        return None
    output = {}
    for name, value in zip(FORWARD, forward, strict=True):
        # Temporary keyed commitments protect the small scalar domains. Only equality persists.
        encoded = value.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
        domain = f"kam:native:restart-trace:v3:{label}:{name}:{value.dtype}:".encode()
        output[name] = hmac.digest(key, domain + encoded, "sha256").hex()
    return output


def cross_mode(forward, default):
    require(set(forward) == set(default), "first-replica forward commitment roster differs")
    comparisons = {}
    for state in forward:
        first, second = forward[state], default[state]
        for scalar in (first, second):
            require(scalar is None or (commissioning.exact_keys(scalar, FORWARD)
                    and all(commissioning.pin(item) for item in scalar.values())),
                    "invalid ephemeral forward commitment structure")
        comparisons[state] = None if first is None or second is None else {
            name: hmac.compare_digest(first[name], second[name]) for name in FORWARD}
    return {"comparison_scope": "first_replica_forward_scalars_only",
            "fits_with_both_forward_traces": sum(row is not None for row in comparisons.values()),
            "equality_by_state": comparisons}


def read_v2(path):
    result = json.loads(commissioning.read_bytes(path, BASELINE_V2)[0])
    require(result["study"] == v2.STUDY and result["job_id"] == BASELINE_V2_JOB
            and result["original_runner_sha256"] == v2.ORIGINAL
            and result["invented_batch_int64_sha256"] == v1.BATCH_SHA
            and result["technical_status"] == "strict_exact_replay_failed"
            and result["diagnosis_complete"] is True and result["fit_count"] == 6
            and all(result[key] is True for key in ("archive_and_cpu_pins_reproduced",
                    "native_initial_parameter_and_moment_words_exact", "different_default_rng_states_with_no_consumption_on_tested_step")),
            "the original native V2 technical baseline differs")
    return result


def run(args):
    policy(args.mode)
    torch.set_num_threads(1)
    job = os.environ.get("SLURM_JOB_ID", "")
    require(native.JOB.fullmatch(job) is not None and job not in (BASELINE_V2_JOB, v2.FAILED_V1_JOB),
            "the trace needs its own registered one-GPU scheduler job")
    commissioning.read_bytes(Path(v1.__file__), v2.ORIGINAL)
    commissioning.read_bytes(Path(v2.__file__), V2_SOURCE)
    baseline = read_v2(args.v2_receipt)
    archives = v1.authenticate(args)
    native.owner_dir(args.forward_handoff.parent)
    key = read_key(args.forward_key)
    handoff_base = {"study": HANDOFF, "job_id": job, "cpu_commissioning_sha256": v1.CPU_AUDIT,
                    "v2_baseline_sha256": BASELINE_V2, "invented_batch_sha256": v1.BATCH_SHA}
    expected_states = {f"{seed}-{arm}" for seed, arm in commissioning.FITS}
    default = None
    if args.mode == "deterministic":
        handoff = json.loads(commissioning.read_bytes(args.forward_handoff, owner_only=True)[0])
        require(commissioning.exact_keys(handoff, (*handoff_base, "commitments"))
                and all(commissioning.equal_tree(handoff[name], value) for name, value in handoff_base.items())
                and commissioning.exact_keys(handoff["commitments"], expected_states),
                "ephemeral default forward commitment does not bind this same job, tape and fit roster")
        default = handoff["commitments"]
    else:
        require(not os.path.lexists(args.forward_handoff), "default forward handoff already exists")

    from run_native_forward import approved_imports, native_precision

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact registered single RTX runtime differs")
    check_runtime_policy(args.mode, runtime_flags(), baseline["runtime_dispatch_flags"])

    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import KL, LiveTokenStack, fingerprint
    from kam_shared_teacher_prefix import reuse_prefix
    from run_fit_probe import verify_registered_model
    from train_kam_adapter_preservation import losses
    from train_kam_pretrained import BATCHES, LENGTH, batch

    require(KL == v1.KL_WEIGHT and tuple(BATCHES) == v1.MICROBATCH and LENGTH + 1 == v1.BATCH_SHAPE[1],
            "archived batch or objective constants differ")
    started = perf_counter()
    require(verify_registered_model(args.root, [fit.identity for fit in archives]) == (
        native.MODEL, native.REVISION, commissioning.GPU), "the original frozen backbone identity differs")
    model, _ = load_registered_model(args.root)
    require(not model.training and tuple(layers_for(model)) == commissioning.LAYERS
            and all(not param.requires_grad for param in model.parameters()),
            "the original frozen native model or adapter placement differs")

    device = torch.device("cuda:0")
    tape, tape_hash = v1.packed_batch(batch, device)
    layout = commissioning.parameters()

    def rng_words():
        return torch.get_rng_state().clone(), torch.cuda.get_rng_state(device).cpu().clone()

    states, commitments = {}, {}
    for fit in archives:
        traces, rng = [], []
        label = f"{fit.seed}-{fit.arm}"
        for replica in (0, 1):
            traced, words = traced_restore(
                fit, tape, model, LiveTokenStack, losses, reuse_prefix, fingerprint, layout, replica,
                device=device, rng_setup=torch.manual_seed, rng_words=rng_words,
                last_layer=commissioning.LAYERS[0], mode=args.mode)
            traces.append(traced)
            rng.append(words)
        require(all(len(words) == 2 for words in rng) and all(
            not v1.same_words(a, b) for a, b in zip(*rng, strict=True)), "replicas did not start with different default RNG words")
        states[label] = pair_summary(*traces, layout)
        commitments[label] = sealed_forward(traces[0].forward, key, label)
        del traces, rng, traced, words

    require(native_precision() == native.REFERENCE_PRECISION and torch.equal(tape.cpu(), v1.invented_words()),
            "runtime precision or fixed invented tape drifted")
    flags = runtime_flags()
    check_runtime_policy(args.mode, flags, baseline["runtime_dispatch_flags"])
    analysis = summarize_states(states)
    comparison = None if default is None else cross_mode(commitments, default)
    if default is None:
        commissioning.write_receipt(args.forward_handoff, {**handoff_base, "commitments": commitments})
    elapsed = perf_counter() - started
    return {"study": STUDY, "job_id": job, "condition": args.mode, "original_v1_runner_sha256": v2.ORIGINAL,
            "original_v2_diagnostic_sha256": BASELINE_V2, "v2_job": BASELINE_V2_JOB, "cpu_commissioning_sha256": v1.CPU_AUDIT,
            "fit_authority_sha256": commissioning.AUTHORITY, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
            "native_precision": native.REFERENCE_PRECISION, "runtime_dispatch_flags": flags,
            "cublas_workspace_config_at_import": WORKSPACE_AT_IMPORT, "executed_kernel_identity_observed": False,
            "invented_batch_shape": list(v1.BATCH_SHAPE), "invented_batch_int64_sha256": tape_hash,
            "replica_attempts": len(states) * 2, "initial_archive_restores_exact": True,
            "distinct_default_cpu_and_cuda_rng_no_consumption": True,
            "cross_mode_forward_comparison": comparison, "raw_gradient_weights_or_loss_words_exported": False,
            "real_corpus_or_benchmark_inputs_opened": False, "training_continuation_run": False,
            "elapsed_verification_and_native_seconds": elapsed, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            **analysis}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ("stage", "fit-authority", "cpu-audit", "v2-receipt", "work", "root", "forward-key", "forward-handoff", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--mode", choices=STRICT, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
        print(commissioning.write_receipt(args.out, result), args.mode, result["technical_status"])
    except ValueError as error:
        parser.exit(1, f"Native restart trace stopped before complete measurement: {error}\n")
    except Exception as error:
        parser.exit(1, f"Native restart trace stopped before complete measurement ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
