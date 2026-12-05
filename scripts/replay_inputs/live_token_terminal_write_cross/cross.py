"""Cross native layer-31 writes after reproducing the archived terminal readout."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from torch.nn import functional as F

import native_contract as spec
from capture import OLD_EXECUTION, SCORE_MANIFEST, WIRE_SHA, WRITE_WIDTH, validate_row
from native_scores import NativeScoreCapture, verify_option_logits
from reduce_native_forward import open_tape, validate_tape, verify_report
from run_native_forward import approved_imports, forward, native_precision, raw_same_words, read_reference_fits

STUDY = "kam-2wiki-native-terminal-cross-v1"
AGES = (64, 256)
WRITE_SOURCE = "0cc645e5e98c3d2ee34135e3139ce9508c9b105b0cf449dab4ba3524fdcec405"
PRIOR_WRITES = {
    731201: "059c48155f6bbe018fe3c96ba574fb4e1644245dd693be31e824627e76f2511e",
    731211: "cd69a650f05f12919f93d895f17990d57ed568d3ae0e731012f1038c16afcc99",
    731221: "f6a4e3a1a0c674a69af94df6f94314c836c5035d3f8cf7d7cea41be9690064ef",
}


@contextmanager
def terminal_adapter(adapter, replacement=None):
    """Capture the native final input and write, or replace only that write."""
    state = {}

    def pre(_module, args):
        spec.require(not state and len(args) == 1 and args[0].ndim == 3 and args[0].shape[0] == 1,
                     "unexpected native terminal adapter call or batch")
        state["before"] = args[0][:, -1:, :].detach().clone()

    def up(_module, _args, value):
        spec.require(set(state) == {"before"} and value.ndim == 3 and value.shape[0] == 1
                     and value.shape[-1] == state["before"].shape[-1] and value.dtype == torch.bfloat16,
                     "unexpected native terminal write")
        state["write"] = value[:, -1:, :].detach().clone()

    def post(_module, _args, output):
        spec.require(set(state) == {"before", "write"} and output.ndim == 3 and output.shape[0] == 1,
                     "unexpected terminal adapter return")
        before, write = state["before"], state["write"]
        original = output[:, -1:, :]
        spec.require(raw_same_words(before + write.to(before.dtype), original),
                     "terminal write no longer reproduces the native addition")
        if replacement is not None:
            spec.require(replacement.shape == write.shape and replacement.dtype == write.dtype
                         and replacement.device == write.device and bool(torch.isfinite(replacement).all()),
                         "unsafe or mismatched write replacement")
            crossed = output.clone(memory_format=torch.preserve_format)
            crossed[:, -1:, :] = before + replacement.to(before.dtype)
            spec.require(raw_same_words(output[:, :-1], crossed[:, :-1]),
                         "term swap touched a nonterminal token")
            return crossed

    with ExitStack() as cleanup:
        for handle in (adapter.register_forward_pre_hook(pre), adapter.up.register_forward_hook(up),
                       adapter.register_forward_hook(post)):
            cleanup.callback(handle.remove)
        yield state
    spec.require(set(state) == {"before", "write"}, "terminal capture is incomplete")


def project(normalization, projection, before, write, precision):
    with precision():
        terminal = before + write.to(before.dtype)
        return F.linear(normalization(terminal), projection)[:, 0].float()


def write_words(folder, receipt, arm, age, states, shape):
    name = f"{arm}-{age}"
    expected = receipt["states"][name]
    spec.require(expected["checkpoint_sha256"] == states[arm][str(age)], "old write and checkpoint differ")
    path = folder / f"{name}.private.npz"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        spec.file_kind(os.fstat(source.fileno()), private=True)
        spec.require(file_digest(source, "sha256").hexdigest() == expected["sha256"], "retained write tape changed")
        source.seek(0)
        with np.load(source, allow_pickle=False) as archive:
            words = archive["write_bf16_words"]
            spec.require(words.dtype == np.uint16 and words.shape == shape, "retained write layout changed")
            return words[:, -1].copy()


@torch.inference_mode()
def record(model, tokenizer, projection, stack, prompts, widths, archived, writers, recipient, precision):
    from eval_kam_pretrained import pad

    canaries = set(spec.extreme_ordinals(widths))
    observer = NativeScoreCapture(stack.modules)
    terminal = stack.modules[-1]
    rows = np.empty((len(prompts), len(spec.ARMS), 2), dtype=np.float32)
    scalar = np.empty((len(prompts), len(spec.ARMS)), dtype=np.float64)
    direction = (projection[1].double() - projection[0].double()) * model.model.norm.weight.double()
    for ordinal, prompt in enumerate(prompts):
        tokens, mask = pad([prompt], tokenizer.pad_token_id)
        spec.require(tokens.shape == mask.shape == (1, widths[ordinal]) and bool(mask.all()),
                     "terminal replay lost its native unpadded presentation")
        with terminal_adapter(terminal) as state:
            logits, observed = forward(model, stack, tokens, mask, projection, observer)
        validate_row(archived, ordinal, observed, logits)
        reference = torch.from_numpy(writers[recipient][ordinal]).view(torch.bfloat16).reshape(1, 1, -1).to(tokens.device)
        spec.require(raw_same_words(reference, state["write"]), "terminal stock write differs from its sealed capture")
        for donor, words in enumerate(writers):
            write = torch.from_numpy(words[ordinal]).view(torch.bfloat16).reshape(1, 1, -1).to(tokens.device)
            dry = project(model.model.norm, projection, state["before"], write, precision)
            spec.require(bool(torch.isfinite(dry).all()), "nonfinite isolated A/B option score")
            if donor == recipient:
                verify_option_logits(logits, dry)
            if ordinal in canaries:
                with terminal_adapter(terminal, write):
                    issued, read = forward(model, stack, tokens, mask, projection, observer)
                # The edit runs after the score calculation. Check that it did not
                # alter any score or physical selection, then verify edited logits.
                validate_row(archived, ordinal, read, logits)
                verify_option_logits(dry, issued)
            rows[ordinal, donor] = dry[0].cpu().numpy()
            scalar[ordinal, donor] = ((state["before"].double() + write.double()) * direction).sum().item()
    return rows, scalar


@torch.inference_mode()
def run(args):
    for directory in (args.out, args.scored, args.prior):
        spec.owner_dir(directory)
    spec.signed(args.scored / "SOURCE.sha256", SCORE_MANIFEST, bytes_out=False)
    spec.signed(args.prior / "SOURCE.sha256", WRITE_SOURCE, bytes_out=False)
    spec.check_protocol(args.scored, args.scored / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    approved_imports(args.scored)
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    spec.require(native_precision() == spec.REFERENCE_PRECISION, "native precision changed")
    wire = spec.read_json(args.scored / "worker/wire.private.json", WIRE_SHA, private=True)
    widths = spec.check_wire(wire)
    prompts = [prompt for family in wire["rows"] for prompt in family["presentations"]]
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    execution = spec.read_json(args.out / "original-execution.safe.json", OLD_EXECUTION)
    original = execution["fits"][str(args.seed)]
    score_folder = args.scored / f"twowiki-native-{args.seed}"
    prior_folder = args.prior / f"writes-{args.seed}"
    for directory in (score_folder, prior_folder):
        spec.owner_dir(directory)
    old_score = spec.read_json(score_folder / "receipt.safe.json", original["terminal_sha256"], private=True)
    old_writes = spec.read_json(prior_folder / "receipt.safe.json", PRIOR_WRITES[args.seed], private=True)
    scores = verify_report(old_score, args.seed, original["job_id_raw"], {"wire_sha256": WIRE_SHA}, wire, widths,
                           authority, spec.NATIVE_PROTOCOL_SHA256, SCORE_MANIFEST)
    spec.require(old_writes["new_source_sha"] == WRITE_SOURCE and old_writes["wire"] == WIRE_SHA
                 and old_writes["seed"] == args.seed, "retained native write worker identity differs")
    fits = read_reference_fits(args.work, authority, args.seed)
    verify_registered_model(args.model, [fit["identity"] for fit in fits.fits.values()])
    spec.signed(args.model / "model/tokenizer.json", spec.TOKENIZER_SHA256, bytes_out=False)
    spec.signed(args.model / "model/tokenizer_config.json", spec.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    banks, pins = admit_weights(args.work, fits, args.seed)
    model, tokenizer = load_registered_model(args.model)
    spec.require(tuple(layers_for(model)) == spec.LAYERS and spec.LAYERS[-1] == len(model.model.layers) - 1
                 and model.lm_head.bias is None and model.config.hidden_size == WRITE_WIDTH
                 and [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"] == [[32], [33]],
                 "adapter is not at the registered terminal layer or readout changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
    job = os.environ["SLURM_JOB_ID"]
    spec.require(spec.JOB.fullmatch(job) and os.environ["SLURM_ARRAY_TASK_ID"] == str(spec.SEEDS.index(args.seed)),
                 "unexpected Slurm fit task")
    destination = args.out / f"terminal-{args.seed}"
    spec.require(not os.path.lexists(destination), "terminal archive already exists")
    temporary = Path(mkdtemp(prefix=f".terminal-{args.seed}-", dir=args.out))
    tapes = {}
    for age in AGES:
        archived_writes = [write_words(prior_folder, old_writes, arm, age, pins,
                           (len(prompts), len(spec.LAYERS), WRITE_WIDTH)) for arm in spec.ARMS]
        raw, numerators = [], []
        for recipient, arm in enumerate(spec.ARMS):
            item = old_writes["states"][f"{arm}-{age}"]
            spec.require(item["score_tape_sha256"] == scores[arm, age], "prior write binds a different score tape")
            archive = open_tape(score_folder / f"{arm}-{age}.private.npz", scores[arm, age])
            validate_tape(archive, widths)
            stack = LiveTokenStack(model, args.seed, arm)
            try:
                spec.require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"],
                             "fresh terminal adapter initialization changed")
                state, expected = banks[arm, age]
                stack.modules.load_state_dict(state, strict=True)
                spec.require(fingerprint(stack.modules.state_dict()) == expected, "terminal weights changed")
                logits, scalar = record(model, tokenizer, projection, stack, prompts, widths, archive,
                                         archived_writes, recipient, mixed_precision)
                spec.require(fingerprint(stack.modules.state_dict()) == expected, "terminal edit mutated weights")
                raw.append(logits)
                numerators.append(scalar)
                print(f"{arm}-{age} verified {len(prompts)} stock rows and eight physical swap/restoration canaries", flush=True)
            finally:
                stack.reset()
                stack.close()
        path = temporary / f"{age}.private.npz"
        with path.open("xb") as handle:
            np.savez(handle, logits=np.stack(raw, axis=1), numerator=np.stack(numerators, axis=1))
            handle.flush()
            os.fsync(handle.fileno())
        with path.open("rb") as handle:
            tapes[str(age)] = {"sha256": file_digest(handle, "sha256").hexdigest(),
                                "checkpoints": [pins[a][str(age)] for a in spec.ARMS]}
    spec.write_once(temporary / "receipt.safe.json", {"study": STUDY, "job": job, "array": os.environ["SLURM_ARRAY_JOB_ID"],
                    "seed": args.seed, "wire": WIRE_SHA, "source": args.source, "prior_write_receipt": PRIOR_WRITES[args.seed],
                    "views_per_age": len(prompts), "calibration_only": True, "states": tapes,
                    "physical_checks_per_recipient_age": 8, "private_outputs_exported": False})
    temporary.rename(destination)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("scored", "prior", "work", "model", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    cli.add_argument("--source", required=True)
    run(cli.parse_args())
