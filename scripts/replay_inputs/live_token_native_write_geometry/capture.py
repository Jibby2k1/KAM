"""Record native final-query contexts and residual writes on the sealed 2Wiki wire."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

import native_contract as spec
from native_scores import NativeScoreCapture, verify_option_logits
from reduce_native_forward import open_tape, validate_tape, verify_report
from run_native_forward import approved_imports, forward, native_precision, raw_same_words, read_reference_fits

STUDY = "kam-2wiki-native-adapter-write-v1"
SCORE_MANIFEST = "f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d"
OLD_EXECUTION = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
WIRE_SHA = "95d1b23baac4833bdc2ead8157ac988aedf17c62507350d08596c63fe66dd124"
CONTEXT_WIDTH = 64
WRITE_WIDTH = 4096


class WriteCapture:
    """Capture already executed values without replacing any forward outputs."""

    def __init__(self, adapters, context_width=CONTEXT_WIDTH, write_width=WRITE_WIDTH):
        self.adapters = tuple(adapters)
        self.context_width = context_width
        self.write_width = write_width
        self.last = None

    @contextmanager
    def installed(self):
        self.last = None
        current = {}
        rows = []

        def start(site, args):
            spec.require(not current and site == len(rows) and len(args) == 1,
                         "expected one native adapter call per layer in registered order")
            current.update(site=site, hidden=args[0].detach())

        def context(site, args):
            spec.require(current.get("site") == site and "context" not in current and len(args) == 1,
                         "native output projection was missing, repeated or out of order")
            current["context"] = args[0].detach()

        def write(site, output):
            spec.require(current.get("site") == site and "context" in current and "write" not in current,
                         "native up projection was missing, repeated or out of order")
            current["write"] = output.detach()

        def finish(site, output):
            spec.require(current.get("site") == site and {"context", "write"} <= current.keys(),
                         "native residual returned without a complete read and write")
            hidden, ctx, up = (current[name] for name in ("hidden", "context", "write"))
            spec.require(hidden.ndim == 3 and hidden.shape[0] == 1 and hidden.shape[-1] == self.write_width
                         and ctx.shape == (*hidden.shape[:2], self.context_width)
                         and up.shape == output.shape == hidden.shape
                         and ctx.dtype == up.dtype == torch.bfloat16 and output.dtype == hidden.dtype,
                         "native write layout or precision differs")
            ctx, up, hidden, returned = (t[0, -1] for t in (ctx, up, hidden, output))
            spec.require(bool(torch.isfinite(ctx).all()) and bool(torch.isfinite(up).all())
                         and raw_same_words(hidden + up.to(hidden.dtype), returned),
                         "the captured up output did not reproduce the executed residual addition")
            rows.append((ctx.clone(), up.clone()))
            current.clear()

        with ExitStack() as handles:
            for i, adapter in enumerate(self.adapters):
                hooks = (
                    adapter.register_forward_pre_hook(lambda _, args, site=i: start(site, args)),
                    adapter.out.register_forward_pre_hook(lambda _, args, site=i: context(site, args)),
                    adapter.up.register_forward_hook(lambda _, _args, value, site=i: write(site, value)),
                    adapter.register_forward_hook(lambda _, _args, value, site=i: finish(site, value)),
                )
                for hook in hooks:
                    handles.callback(hook.remove)
            yield
        spec.require(not current and len(rows) == len(self.adapters), "the adapter write capture is incomplete")
        self.last = tuple(torch.stack(what) for what in zip(*rows, strict=True))


def same_float_np(lhs, rhs):
    return lhs.dtype == rhs.dtype == np.float32 and np.array_equal(lhs.view(np.uint32), rhs.view(np.uint32))


def validate_row(archived, ordinal, captured, logits):
    begin, end = archived["offsets"][ordinal:ordinal + 2]
    scores = captured.scores[0].permute(2, 0, 1).contiguous().cpu().numpy()
    indices = captured.top_indices[0].to(torch.int16).cpu().numpy()
    spec.require(same_float_np(scores, archived["scores"][begin:end])
                 and np.array_equal(indices, archived["top"][ordinal])
                 and same_float_np(logits[0].cpu().numpy(), archived["logits"][ordinal]),
                 f"forward observer changed archived score, selection or option words at blind ordinal {ordinal}")


def record(model, stack, tokenizer, projection, prompts, widths, archived):
    from eval_kam_pretrained import pad

    scoring = NativeScoreCapture(stack.modules)
    writing = WriteCapture(stack.modules)
    canary = spec.extreme_ordinals(widths)
    contexts = np.empty((len(prompts), len(spec.LAYERS), CONTEXT_WIDTH), dtype=np.uint16)
    writes = np.empty((len(prompts), len(spec.LAYERS), WRITE_WIDTH), dtype=np.uint16)
    for ordinal, prompt in enumerate(prompts):
        tokens, mask = pad([prompt], tokenizer.pad_token_id)
        spec.require(tokens.shape == mask.shape == (1, widths[ordinal]) and bool(mask.all()),
                     "the wire did not enter an unpadded native B1 call")
        if ordinal in canary:
            plain, _ = forward(model, stack, tokens, mask, projection)
        with writing.installed():
            logits, observed = forward(model, stack, tokens, mask, projection, scoring)
        validate_row(archived, ordinal, observed, logits)
        for destination, tensor in zip((contexts, writes), writing.last, strict=True):
            destination[ordinal] = tensor.view(torch.uint16).cpu().numpy()
        if ordinal in canary:
            verify_option_logits(plain, logits)
            with writing.installed():
                repeated, scores = forward(model, stack, tokens, mask, projection, scoring)
            validate_row(archived, ordinal, scores, repeated)
            for destination, tensor in zip((contexts, writes), writing.last, strict=True):
                spec.require(np.array_equal(destination[ordinal], tensor.view(torch.uint16).cpu().numpy()),
                             "width-extreme canary did not repeat exactly")
    return {"context_bf16_words": contexts, "write_bf16_words": writes}


@torch.inference_mode()
def run(args):
    spec.owner_dir(args.scored)
    spec.owner_dir(args.out)
    spec.signed(args.scored / "SOURCE.sha256", SCORE_MANIFEST, bytes_out=False)
    spec.check_protocol(args.scored, args.scored / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    approved_imports(args.scored)
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from run_fit_probe import admit_weights, verify_registered_model

    spec.require(native_precision() == spec.REFERENCE_PRECISION, "native hardware or numeric precision changed")
    wire = spec.read_json(args.scored / "worker/wire.private.json", WIRE_SHA, private=True)
    widths = spec.check_wire(wire)
    prompts = [tokens for row in wire["rows"] for tokens in row["presentations"]]
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    execution = spec.read_json(args.out / "original-execution.safe.json", OLD_EXECUTION)
    original = execution["fits"][str(args.seed)]
    folder = args.scored / f"twowiki-native-{args.seed}"
    spec.owner_dir(folder)
    receipt = spec.read_json(folder / "receipt.safe.json", original["terminal_sha256"])
    scores = verify_report(receipt, args.seed, original["job_id_raw"], {"wire_sha256": WIRE_SHA}, wire, widths,
                           authority, spec.NATIVE_PROTOCOL_SHA256, SCORE_MANIFEST)
    fits = read_reference_fits(args.work, authority, args.seed)
    verify_registered_model(args.model, [fit["identity"] for fit in fits.fits.values()])
    spec.signed(args.model / "model/tokenizer.json", spec.TOKENIZER_SHA256, bytes_out=False)
    spec.signed(args.model / "model/tokenizer_config.json", spec.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    states, pins = admit_weights(args.work, fits, args.seed)
    model, tokenizer = load_registered_model(args.model)
    spec.require(tuple(layers_for(model)) == spec.LAYERS and model.lm_head.bias is None
                 and [tokenizer.encode(c, add_special_tokens=False) for c in "AB"] == [[32], [33]],
                 "native adapter sites or answer alphabet changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))

    job = os.environ["SLURM_JOB_ID"]
    spec.require(spec.JOB.fullmatch(job) and os.environ.get("SLURM_ARRAY_TASK_ID") == str(spec.SEEDS.index(args.seed)),
                 "worker is outside its registered Slurm fit task")
    final = args.out / f"writes-{args.seed}"
    spec.require(not os.path.lexists(final), "fit output already exists")
    temporary = Path(mkdtemp(prefix=f".writes-{args.seed}-", dir=args.out))
    tapes = {}
    for arm in spec.ARMS:
        stack = LiveTokenStack(model, args.seed, arm)
        try:
            spec.require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"],
                         "fresh native initialization changed")
            for age in spec.AGES:
                bank, expected = states[arm, age]
                stack.modules.load_state_dict(bank, strict=True)
                spec.require(fingerprint(stack.modules.state_dict()) == expected, "checkpoint tensor words changed")
                archived = open_tape(folder / f"{arm}-{age}.private.npz", scores[arm, age])
                validate_tape(archived, widths)
                arrays = record(model, stack, tokenizer, projection, prompts, widths, archived)
                spec.require(fingerprint(stack.modules.state_dict()) == expected, "observation changed frozen weights")
                name = f"{arm}-{age}"
                path = temporary / f"{name}.private.npz"
                with path.open("xb") as handle:
                    np.savez(handle, **arrays)
                    handle.flush()
                    os.fsync(handle.fileno())
                with path.open("rb") as handle:
                    tapes[name] = {"sha256": file_digest(handle, "sha256").hexdigest(),
                                   "checkpoint_sha256": pins[arm][str(age)], "score_tape_sha256": scores[arm, age]}
                print(f"{name} verified {len(prompts)} complete archived views", flush=True)
        finally:
            stack.reset()
            stack.close()
    spec.write_once(temporary / "receipt.safe.json", {"study": STUDY, "seed": args.seed, "job": job,
                    "array": os.environ["SLURM_ARRAY_JOB_ID"], "wire": WIRE_SHA, "layers": spec.LAYERS,
                    "states": tapes, "views_per_state": len(prompts), "outputs_exported": False,
                    "new_source_sha": args.source_sha, "reference_execution": OLD_EXECUTION})
    temporary.rename(final)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("scored", "work", "model", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    cli.add_argument("--source-sha", required=True)
    run(cli.parse_args())
