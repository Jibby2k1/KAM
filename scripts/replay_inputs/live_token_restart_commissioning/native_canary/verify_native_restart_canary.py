"""Exercise a single invented batch twice from each authenticated native step-256 restart."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from time import perf_counter

import torch

import native_contract as native
import verify_live_token_restart as commissioning


STUDY = "kam-live-token-age256-native-step-repeatability-v1"
CPU_AUDIT = "cc63c226ff619c072d121e84674e1fe2bd9137404e16f7dfd8fc41b63d2ccde8"
RUNTIME_SOURCE = "c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8"
BATCH_SHAPE, MICROBATCH = (8, 513), (4, 2, 2)
BATCH_SHA = "4673a91a4d765e728e7f672ca2fb21f74a28976fa3ad83950a7c9136b7145d62"
KL_WEIGHT = .5
CANARY_STEP = commissioning.AGE + 1
KL_PHASE = (CANARY_STEP - 1) % 4
RNG_PROBES = (901283, 901291)


require = commissioning.require


@dataclass(frozen=True)
class Fit:
    seed: int
    arm: str
    identity: dict
    raw: bytes
    archived_hashes: dict


@dataclass(frozen=True)
class StepResult:
    adapter: dict
    optimizer: dict
    losses: tuple


def CPU_authority(value):
    expected = {
        "study": commissioning.STUDY, "age": commissioning.AGE, "fit_authority_sha256": commissioning.AUTHORITY,
        "original_training_spec_sha256": commissioning.TRAINING,
        "archived_training_token_manifest_sha256": commissioning.CORPUS,
        "fixed_fits": len(commissioning.FITS), "native_parameters_per_fit": len(commissioning.parameters()),
        "terminal_lr_ieee754_binary64_big_endian_hex": commissioning.bytes64(commissioning.TERMINAL_LR).hex(),
        "all_restarts_structurally_admitted": True, "paired_original_training_identities_match": True,
        "historical_optimizer_identity_independently_attested": False, "rng_state_saved_in_restart": False,
        "native_next_step_determinism_checked": False, "native_model_loaded": False,
        "training_continuation_run": False, "raw_parameter_or_optimizer_words_exported": False,
    }
    require(commissioning.exact_keys(value, (*expected, "restart_fits", "current_restart_file_pins_supplied")) and
            all(commissioning.equal_tree(value[key], answer) for key, answer in expected.items()),
            "the original complete CPU restart commissioning authority differs")
    states = value["restart_fits"]
    require(commissioning.exact_keys(states, (f"{seed}-{arm}" for seed, arm in commissioning.FITS))
            and type(value["current_restart_file_pins_supplied"]) is bool,
            "the CPU restart commissioning omitted a fixed state")
    return states


def authenticate(args):
    native.owner_dir(args.stage)
    native.owner_dir(args.out.parent)
    require(not os.path.lexists(args.out), "the canary safe output already exists")
    native.signed(args.stage / "SOURCE.sha256", RUNTIME_SOURCE, bytes_out=False)
    reviews = CPU_authority(json.loads(commissioning.read_bytes(args.cpu_audit, CPU_AUDIT)[0]))
    authority = commissioning.docket(json.loads(commissioning.read_bytes(args.fit_authority, commissioning.AUTHORITY)[0]))
    commissioning.read_bytes(args.work / "training.json", commissioning.TRAINING)
    layout = commissioning.parameters()
    archives = []
    for seed, arm in commissioning.FITS:
        name = f"{seed}-{arm}"
        approved = authority[str(seed)][arm]
        prior = reviews[name]
        recipe = approved["training_receipt_sha256"]
        reference = approved["checkpoints"][str(commissioning.AGE)]
        restart_pin = prior["examined_restart_file_sha256"]
        require(prior["seed"] == seed and prior["arm"] == arm
                and prior["training_receipt_sha256"] == recipe and prior["archived_snapshot_sha256"] == reference
                and commissioning.pin(restart_pin), "CPU proof and registered archive identity disagree")
        train_raw, _ = commissioning.read_bytes(args.work / f"train-{name}.json", recipe)
        ref_raw, _ = commissioning.read_bytes(args.work / f"adapter-{name}-{commissioning.AGE}.pt", reference, limit=16 * 1024**2)
        restart_raw, _ = commissioning.read_bytes(args.work / f"restart-{name}.pt", restart_pin, limit=64 * 1024**2, owner_only=True)
        training = json.loads(train_raw)
        checked = commissioning.check_restart(commissioning.load_payload(restart_raw), commissioning.load_payload(ref_raw),
                                              training, seed, arm, approved, layout)
        require(commissioning.equal_tree(prior, {**checked, "seed": seed, "arm": arm, "training_receipt_sha256": recipe,
                 "archived_snapshot_sha256": reference, "examined_restart_file_sha256": restart_pin}),
                "CPU restart audit no longer reproduces its original exact checks")
        archives.append(Fit(seed, arm, training["identity"], restart_raw, checked))
    return archives


def invented_words():
    row = torch.arange(BATCH_SHAPE[0], dtype=torch.int64)[:, None]
    col = torch.arange(BATCH_SHAPE[1], dtype=torch.int64)[None, :]
    return 1024 + (8191 * row + 17 * col + (row + 1) * (col.square() + 3 * col)) % 120000


def packed_batch(batch_function, device):
    """Convert the invented words through the original production batch packer."""
    expected = invented_words()
    streams = [part.flatten().to(device=device, dtype=torch.int32) for part in expected.split(MICROBATCH)]
    starts = [torch.arange(count, device=device) * BATCH_SHAPE[1] for count in MICROBATCH]
    offsets = torch.arange(BATCH_SHAPE[1], device=device)
    packed = batch_function(streams, starts, offsets)
    require(packed.shape == BATCH_SHAPE and packed.dtype == torch.int64 and torch.equal(packed.cpu(), expected)
            and bool(((expected >= 0) & (expected < 128000)).all()),
            "native packing drifted from the fixed invented 513-token tape")
    digest = sha256(commissioning.numpy_words(expected)).hexdigest()
    require(digest == BATCH_SHA, "the invented batch bytes differ from the fixed canary commitment")
    return packed, digest


def native_one_update(model, stack, optimizer, params, packed, reuse_prefix, losses, *, last_layer):
    """Keep the archived operation order and the restored terminal LR for one technical update."""
    optimizer.zero_grad(set_to_none=True)
    with reuse_prefix(model, stack, last_layer):
        ce, kl = losses(model, stack, packed, KL_WEIGHT, KL_PHASE)
    combined = ce + KL_WEIGHT * kl
    combined.backward()
    clip = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    scalars = (ce, kl, combined, clip)
    require(all(value.shape == () and value.dtype in (torch.float32, torch.bfloat16)
                and bool(torch.isfinite(value)) for value in scalars)
            and float(ce.detach()) >= 0. and float(clip.detach()) > 0., "invented native update has invalid loss or zero gradient")
    return tuple(value.detach().cpu().clone() for value in scalars)


def cpu_tensor(tensor):
    return tensor.detach().to("cpu", copy=True)


def capture_adapter(modules, layout):
    now = {name: cpu_tensor(value) for name, value in modules.state_dict().items()}
    commissioning.check_adapter(now, layout)
    return now


def capture_optimizer(optimizer, layout, step, device):
    raw = optimizer.state_dict()
    require(commissioning.exact_keys(raw, ("param_groups", "state")) and len(raw["param_groups"]) == 1
            and commissioning.exact_keys(raw["state"], range(len(layout))), "restored native optimizer slot inventory differs")
    group = raw["param_groups"][0]
    commissioning.verify_group(group, layout)
    captured = {"param_groups": [dict(group)], "state": {}}
    for index, (_name, shape) in enumerate(layout):
        values = raw["state"][index]
        require(commissioning.exact_keys(values, commissioning.KINDS) and all(
            torch.device(value.device) == torch.device(device) for value in values.values()),
            "the native fused AdamW counter or state was restored on the wrong device")
        words = {kind: cpu_tensor(value) for kind, value in values.items()}
        require(commissioning.fp32(words["step"], ()) and commissioning.numpy_words(words["step"]) == struct.pack("<f", step)
                and all(commissioning.fp32(words[kind], shape) for kind in ("exp_avg", "exp_avg_sq"))
                and bool((words["exp_avg_sq"] >= 0.).all()), "native post-step moment layout, counter or words differ")
        captured["state"][index] = words
    return captured


def same_words(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and a.device.type == b.device.type == "cpu"
            and torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),
                            b.detach().reshape(-1).contiguous().view(torch.uint8)))


def same_adapter(a, b):
    return tuple(a) == tuple(b) and all(same_words(a[name], b[name]) for name in a)


def same_optimizer(a, b):
    return (commissioning.equal_tree(a["param_groups"], b["param_groups"])
            and all(commissioning.exact_keys(b["state"], a["state"]) and same_words(a["state"][i][k], b["state"][i][k])
                    for i in a["state"] for k in commissioning.KINDS))


def compare(one, two):
    require(all(same_words(a, b) for a, b in zip(one.losses, two.losses, strict=True)),
            "independent native replica loss or clipping words differ")
    require(same_adapter(one.adapter, two.adapter), "independent native replica updated adapter words differ")
    require(same_optimizer(one.optimizer, two.optimizer), "independent native replica updated AdamW words differ")


def exact_restore_and_step(fit, tape, model, live_stack, archived_losses, prefix_reuse, native_fingerprint, layout,
                           replica, *, device, rng_setup, rng_words, last_layer):
    # Deserialize the same sealed bytes anew and instantiate an independent parameter stack and fused optimizer.
    source = commissioning.load_payload(fit.raw)
    stack = live_stack(model, fit.seed, fit.arm)
    try:
        require(native_fingerprint(stack.modules.state_dict()) == fit.identity["initial_sha256"],
                "the archived native parameter registration or initialization differs")
        stack.modules.load_state_dict(source["adapter"], strict=True)
        params = list(stack.modules.parameters())
        optimizer = torch.optim.AdamW(params, lr=commissioning.PEAK_LR, weight_decay=.01, fused=True)
        optimizer.load_state_dict(source["optimizer"])
        original = capture_adapter(stack.modules, layout)
        moments = capture_optimizer(optimizer, layout, commissioning.AGE, device)
        require(same_adapter(original, source["adapter"]) and same_optimizer(moments, source["optimizer"])
                and commissioning.check_adapter(original, layout) == fit.archived_hashes["adapter_fingerprint_sha256"]
                and commissioning.verify_optimizer(moments, layout, original) == fit.archived_hashes["current_adamw_state_fingerprint_sha256"],
                "the GPU restore differs from the exact admitted step-256 parameter or AdamW words")

        rng_setup(RNG_PROBES[replica])
        before_rng = rng_words()
        losses = native_one_update(model, stack, optimizer, params, tape, prefix_reuse, archived_losses, last_layer=last_layer)
        after_rng = rng_words()
        require(all(same_words(a, b) for a, b in zip(before_rng, after_rng, strict=True)),
                "the native one-step block consumed the tested default RNG stream")
        updated = capture_adapter(stack.modules, layout)
        updated_moments = capture_optimizer(optimizer, layout, CANARY_STEP, device)
        require(not same_adapter(original, updated), "the technical canary did not change any trainable parameter words")
        return StepResult(updated, updated_moments, losses), before_rng
    finally:
        stack.reset()
        stack.close()


def run(args):
    torch.set_num_threads(1)
    job = os.environ.get("SLURM_JOB_ID", "")
    require(native.JOB.fullmatch(job) is not None, "a registered one-GPU scheduler task is required")
    archives = authenticate(args)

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

    require(KL == KL_WEIGHT and tuple(BATCHES) == MICROBATCH and LENGTH + 1 == BATCH_SHAPE[1],
            "archived batch or objective constants differ")
    started = perf_counter()
    require(verify_registered_model(args.root, [fit.identity for fit in archives]) == (
        native.MODEL, native.REVISION, commissioning.GPU), "the original frozen backbone identity differs")
    model, _ = load_registered_model(args.root)
    require(not model.training and tuple(layers_for(model)) == commissioning.LAYERS
            and all(not p.requires_grad for p in model.parameters()),
            "the original frozen native model or adapter placement differs")

    device = torch.device("cuda:0")
    tape, tape_hash = packed_batch(batch, device)
    layout = commissioning.parameters()

    def rng_words():
        return torch.get_rng_state().clone(), torch.cuda.get_rng_state(device).cpu().clone()

    for fit in archives:
        a, a_rng = exact_restore_and_step(fit, tape, model, LiveTokenStack, losses, reuse_prefix, fingerprint, layout, 0,
                                         device=device, rng_setup=torch.manual_seed, rng_words=rng_words,
                                         last_layer=commissioning.LAYERS[0])
        b, b_rng = exact_restore_and_step(fit, tape, model, LiveTokenStack, losses, reuse_prefix, fingerprint, layout, 1,
                                         device=device, rng_setup=torch.manual_seed, rng_words=rng_words,
                                         last_layer=commissioning.LAYERS[0])
        require(len(a_rng) == 2 and all(not same_words(left, right) for left, right in zip(a_rng, b_rng, strict=True)),
                "the replica probes did not start with different CPU and CUDA default RNG states")
        compare(a, b)
        del a, b
    require(native_precision() == native.REFERENCE_PRECISION and torch.equal(tape.cpu(), invented_words()),
            "runtime precision or fixed invented tape drifted")
    elapsed = perf_counter() - started
    return {
        "study": STUDY, "job_id": job, "restart_age": commissioning.AGE,
        "cpu_commissioning_sha256": CPU_AUDIT, "fit_authority_sha256": commissioning.AUTHORITY,
        "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "runtime_source_sha256": RUNTIME_SOURCE,
        "native_precision": native.REFERENCE_PRECISION, "fit_count": len(archives), "replicas_per_fit": 2,
        "temporary_optimizer_updates": 2 * len(archives), "invented_batch_shape": list(BATCH_SHAPE),
        "invented_batch_int64_sha256": tape_hash, "kl_phase_tested": KL_PHASE,
        "restored_terminal_lr_bits": commissioning.bytes64(commissioning.TERMINAL_LR).hex(),
        "archive_and_cpu_pins_reproduced": True, "native_initial_parameter_and_moment_words_exact": True,
        "native_loss_clip_updated_adapter_and_adamw_words_repeat_exactly": True,
        "different_default_rng_states_with_no_consumption_on_tested_step": True,
        "historical_rng_words_recovered": False, "historical_optimizer_identity_independently_attested": False,
        "real_corpus_or_benchmark_read": False, "training_continuation_run": False,
        "updated_checkpoints_or_score_words_exported": False, "elapsed_verification_and_native_seconds": elapsed,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ("stage", "fit-authority", "cpu-audit", "work", "root", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args)
        print(commissioning.write_receipt(args.out, result), args.out.name)
    except ValueError as error:
        parser.exit(1, f"Native restart canary stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Native restart canary stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
