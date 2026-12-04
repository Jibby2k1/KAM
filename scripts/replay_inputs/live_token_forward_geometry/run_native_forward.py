"""Score only the authenticated blind 2Wiki token tape on frozen native fits."""

from argparse import ArgumentParser
from hashlib import file_digest
from importlib.machinery import PathFinder
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np
import torch

import native_contract as spec


def approved_imports(stage):
    paths = {}
    for name in spec.SOURCE_PINS:
        found = find_spec(name.removesuffix(".py"))
        spec.require(found is not None and found.origin is not None, "a registered native helper could not be resolved")
        paths[name] = Path(found.origin)
    spec.old_source_pins(paths)
    locations = {}
    for name, path in sorted(spec.archived_module_files(stage).items()):
        parent, _, _ = name.rpartition(".")
        search = locations[parent] if parent else None
        found = PathFinder.find_spec(name, search)
        spec.require(found is not None and found.origin is not None and Path(found.origin).resolve() == path.resolve(),
                     "an archived computation import escaped the authenticated runtime")
        locations[name] = found.submodule_search_locations


def read_reference_fits(work, authority, seed):
    from fit_probe_layout import read_pinned, train_fit
    import json

    spec.signed(work / "training.json", spec.FIT_TRAINING_SHA256, bytes_out=False)
    fits = {}
    for arm in spec.ARMS:
        approved = authority["fits"][str(seed)][arm]
        record = json.loads(read_pinned(work / f"train-{seed}-{arm}.json", approved["training_receipt_sha256"]))
        fit = train_fit(record, seed, arm)
        spec.require({str(age): pin for age, pin in fit["checkpoints"].items()} == approved["checkpoints"]
                     and fit["identity"]["exposure_sha256"] == approved["exposure_sha256"],
                     "training checkpoint or data exposure commitment changed")
        fits[arm] = fit
    paired = [{key: value for key, value in fit["identity"].items() if key != "arm"} for fit in fits.values()]
    spec.require(paired[0] == paired[1], "frozen fit pair differs in common initialization and training data")
    return SimpleNamespace(fits=fits)


def raw_same_words(first, second):
    return (first.shape == second.shape and first.dtype == second.dtype and first.device == second.device
            and torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)))


def packed_arrays(widths):
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    spec.require(0 < offsets[-1] < np.iinfo(np.int32).max and max(widths) < np.iinfo(np.int16).max,
                 "presentation geometry exceeds archived physical tape dtype")
    return {"offsets": offsets.astype(np.int32), "scores": np.empty((offsets[-1], len(spec.LAYERS), spec.HEADS), np.float32),
            "top": np.empty((len(widths), len(spec.LAYERS), spec.HEADS, spec.TOP_K), np.int16),
            "logits": np.empty((len(widths), 2), np.float32)}


def pack(arrays, ordinal, capture, logits):
    start, stop = arrays["offsets"][ordinal:ordinal + 2]
    arrays["scores"][start:stop] = capture.scores[0].permute(2, 0, 1).cpu().numpy()
    arrays["top"][ordinal] = capture.top_indices[0].to(torch.int16).cpu().numpy()
    arrays["logits"][ordinal] = logits[0].cpu().numpy()


def check_logits(logits):
    spec.require(logits.dtype == torch.float32 and logits.shape == (1, 2) and bool(torch.isfinite(logits).all()),
                 "option projection no longer returns finite native FP32 A/B words")


def forward(model, stack, tokens, mask, projection, observer=None):
    from eval_kam_pretrained import next_logits

    stack.reset()
    if observer is None:
        logits, cache = next_logits(model, stack, tokens, mask, projection=projection)
        capture = None
    else:
        with observer.installed(mask):
            logits, cache = next_logits(model, stack, tokens, mask, projection=projection)
        capture = observer.last
        spec.require(capture is not None and observer.calls == (1,) * len(spec.LAYERS)
                     and capture.scores.shape == (1, len(spec.LAYERS), spec.HEADS, tokens.shape[-1])
                     and capture.top_indices.shape == (1, len(spec.LAYERS), spec.HEADS, spec.TOP_K)
                     and torch.equal(capture.legal_keys, mask), "native capture did not retain the complete legal B1 row")
    spec.require(cache is None, "native passive forward unexpectedly returned decoder cache")
    check_logits(logits)
    return logits, capture


@torch.inference_mode()
def capture_checkpoint(model, stack, tokenizer, projection, prompts, widths, canary):
    from eval_kam_pretrained import pad
    from native_scores import NativeScoreCapture, verify_option_logits

    arrays = packed_arrays(widths)
    observer = NativeScoreCapture(stack.modules)
    for ordinal in (*canary, *(i for i in range(len(prompts)) if i not in canary)):
        tokens, mask = pad([prompts[ordinal]], tokenizer.pad_token_id)
        spec.require(tokens.shape == mask.shape == (1, widths[ordinal]) and mask.dtype == torch.bool
                     and bool(mask.all()), "owner wire did not enter the original unpadded native B1 call")
        if ordinal in canary:
            plain, _ = forward(model, stack, tokens, mask, projection)
        logits, capture = forward(model, stack, tokens, mask, projection, observer)
        if ordinal in canary:
            repeat, checked = forward(model, stack, tokens, mask, projection, observer)
            verify_option_logits(plain, logits)
            verify_option_logits(logits, repeat)
            spec.require(raw_same_words(capture.scores, checked.scores)
                         and raw_same_words(capture.top_indices, checked.top_indices)
                         and raw_same_words(capture.legal_keys, checked.legal_keys),
                         "the repeated width-extreme native score or physical selection changed words")
        pack(arrays, ordinal, capture, logits)
    stack.reset()
    return arrays


def native_precision():
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}


def run(args):
    # All source imports get checked by digest and by the stage manifest before use.
    spec.owner_dir(args.stage)
    spec.check_protocol(args.stage, args.protocol, args.protocol_sha256)
    spec.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    approved_imports(args.stage)
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from run_fit_probe import admit_weights, verify_registered_model

    spec.owner_dir(args.wire.parent)
    job = os.environ.get("SLURM_JOB_ID", "")
    array = os.environ.get("SLURM_ARRAY_JOB_ID", "")
    spec.require(spec.JOB.fullmatch(job) and spec.JOB.fullmatch(array)
                 and os.environ.get("SLURM_ARRAY_TASK_ID") == str(spec.SEEDS.index(args.seed)),
                 "the native worker requires its own registered Slurm fit task")
    spec.require(torch.cuda.is_available() and native_precision() == spec.REFERENCE_PRECISION,
                 "the native execution differs from archived RTX precision")
    wire = spec.read_json(args.wire, args.wire_sha256, private=True)
    widths = spec.check_wire(wire)
    canary = spec.extreme_ordinals(widths)
    prompts = [tokens for row in wire["rows"] for tokens in row["presentations"]]
    authority = spec.fit_authority(args.fit_authority)
    fits = read_reference_fits(args.work, authority, args.seed)
    runtime = verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()])
    spec.require(runtime == (spec.MODEL, spec.REVISION, spec.REFERENCE_PRECISION["gpu"]), "native model context differs")
    spec.signed(args.root / "model/tokenizer.json", spec.TOKENIZER_SHA256, bytes_out=False)
    spec.signed(args.root / "model/tokenizer_config.json", spec.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    banks, pins = admit_weights(args.work, fits, args.seed)

    destination = args.stage / f"twowiki-native-{args.seed}"
    spec.require(not os.path.lexists(destination), "a native worker result for this fit already exists")
    temp = Path(mkdtemp(prefix=f".twowiki-native-{args.seed}-", dir=args.stage))
    spec.owner_dir(temp)
    model, tokenizer = load_registered_model(args.root)
    spec.require(tuple(layers_for(model)) == spec.LAYERS and model.lm_head.bias is None
                 and [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"] == [[32], [33]],
                 "native adapter layers or answer alphabet differs")
    runs = {}
    with torch.inference_mode():
        projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
        for arm in spec.ARMS:
            stack = LiveTokenStack(model, args.seed, arm)
            runs[arm] = {}
            try:
                spec.require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"],
                             "fresh adapter initialization differs from the archived native stack")
                for age in spec.AGES:
                    weights, expected = banks[arm, age]
                    stack.modules.load_state_dict(weights, strict=True)
                    spec.require(fingerprint(stack.modules.state_dict()) == expected,
                                 "issued native checkpoint differs before observation")
                    arrays = capture_checkpoint(model, stack, tokenizer, projection, prompts, widths, canary)
                    spec.require(fingerprint(stack.modules.state_dict()) == expected,
                                 "native observation changed any adapter words")
                    path = temp / f"{arm}-{age}.private.npz"
                    with path.open("xb") as out:
                        np.savez(out, **arrays)
                        out.flush()
                        os.fsync(out.fileno())
                    with path.open("rb") as inp:
                        pin = file_digest(inp, "sha256").hexdigest()
                    runs[arm][str(age)] = {"adapter_sha256": pins[arm][str(age)], "tape_sha256": pin}
                    del arrays
            finally:
                stack.reset()
                stack.close()

    spec.require(native_precision() == spec.REFERENCE_PRECISION, "native run changed numeric precision")
    result = spec.common_receipt(args.seed, wire, args.wire_sha256, args.protocol_sha256,
                                 args.source_manifest_sha256, widths)
    result.update(job_id=job, array_job_id=array, states=runs)
    spec.write_once(temp / "receipt.safe.json", result)
    temp.rename(destination)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "work", "stage", "wire", "protocol", "fit-authority"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("wire-sha256", "protocol-sha256", "source-manifest-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
