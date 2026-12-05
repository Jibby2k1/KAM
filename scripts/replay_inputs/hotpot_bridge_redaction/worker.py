"""Run the original unobserved native A/B evaluator on a blind redaction wire."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import native_contract as native
from run_native_forward import approved_imports, forward, native_precision, raw_same_words, read_reference_fits

WIRE_STUDY = "kam-hotpot-bridge-redaction-wire-v1"
TAPE_STUDY = "kam-hotpot-bridge-redaction-native-tape-v1"
RECEIPT_STUDY = "kam-hotpot-bridge-redaction-native-receipt-v1"
HOST_RUNTIME = "f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d"
MIN_FAMILIES, MAX_FAMILIES = 48, 192


def check_wire(wire, protocol_pin):
    native.require(type(wire) is dict and set(wire) == {"study", "protocol_sha256", "source_lock_sha256",
                   "option_tokens", "rows"}
                   and wire["study"] == WIRE_STUDY and wire["protocol_sha256"] == protocol_pin
                   and type(wire["source_lock_sha256"]) is str and native.HEX.fullmatch(wire["source_lock_sha256"])
                   and wire["option_tokens"] == [32, 33] and type(wire["rows"]) is list
                   and len(wire["rows"]) % 6 == 0 and MIN_FAMILIES <= len(wire["rows"])//6 <= MAX_FAMILIES,
                   "expected the complete independently enrolled bridge-redaction wire")
    identities = []
    for row in wire["rows"]:
        native.require(type(row) is dict and set(row) == {"id", "input_ids"}
                       and type(row["id"]) is str and native.HEX.fullmatch(row["id"]), "unexpected blind view key")
        tokens = row["input_ids"]
        native.require(type(tokens) is list and len(native.HEADER)*2 < len(tokens) <= native.MAX_WIDTH
                       and tokens[:len(native.HEADER)] == native.HEADER and tokens[-len(native.SUFFIX):] == native.SUFFIX
                       and all(type(word) is int and 0 <= word < native.VOCAB_SIZE for word in tokens),
                       "unexpected Llama native question row")
        identities.append(row["id"])
    native.require(identities == sorted(set(identities)), "blind wire order or unique view identity changed")
    return wire["rows"]


@torch.inference_mode()
def score_rows(model, stack, tokenizer, projection, rows):
    from eval_kam_pretrained import pad

    extremes = sorted(range(len(rows)), key=lambda i: (len(rows[i]["input_ids"]), i))
    repeats = {extremes[0], extremes[-1]}
    scores = {}
    for i, row in enumerate(rows):
        ids = row["input_ids"]
        inputs, mask = pad([ids], tokenizer.pad_token_id)
        native.require(inputs.shape == mask.shape == (1, len(ids)) and mask.dtype == torch.bool and bool(mask.all()),
                       "historical ordinary unpadded B1 path required")
        words, _ = forward(model, stack, inputs, mask, projection)
        if i in repeats:
            checked, _ = forward(model, stack, inputs, mask, projection)
            native.require(raw_same_words(words, checked), "native width-extreme repeat changed A/B words")
        scores[row["id"]] = words[0].tolist()
    stack.reset()
    return scores


def run(args):
    native.owner_dir(args.stage)
    native.owner_dir(args.wire.parent)
    native.signed(args.stage/"PROTOCOL.md", args.protocol_sha256, bytes_out=False)
    native.signed(args.stage/"SOURCE.sha256", args.stage_sha256, bytes_out=False)
    native.signed(args.runtime/"SOURCE.sha256", HOST_RUNTIME, bytes_out=False)
    approved_imports(args.runtime)
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from run_fit_probe import admit_weights, verify_registered_model

    seed = args.seed
    job, array = (os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID"))
    native.require(native.JOB.fullmatch(job) and native.JOB.fullmatch(array)
                   and os.environ.get("SLURM_ARRAY_TASK_ID") == str(native.SEEDS.index(seed))
                   and os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000"
                   and os.environ.get("SLURM_JOB_ACCOUNT") in ("joel.harley", "uf-dsi"),
                   "registered non-Bala RTX fit array required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    native.require(torch.cuda.is_available() and torch.cuda.device_count() == 1
                   and native_precision() == native.REFERENCE_PRECISION, "archived exact native precision required")
    wire = native.read_json(args.wire, args.wire_sha256, private=True)
    rows = check_wire(wire, args.protocol_sha256)

    authority = native.fit_authority(args.fit_authority)
    fits = read_reference_fits(args.work, authority, seed)
    runtime = verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()])
    native.require(runtime == (native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]),
                   "registered model context changed")
    for asset, pin in (("tokenizer.json", native.TOKENIZER_SHA256), ("tokenizer_config.json", native.TOKENIZER_CONFIG_SHA256)):
        native.signed(args.root/"model"/asset, pin, bytes_out=False)
    banks, pins = admit_weights(args.work, fits, seed)

    results = args.stage/"results"
    native.owner_dir(results)
    output = results/f"bridge-redaction-{array}-{seed}"
    native.require(not os.path.lexists(output), "native output already exists")
    model, tokenizer = load_registered_model(args.root)
    native.require(tuple(layers_for(model)) == native.LAYERS and model.lm_head.bias is None
                   and [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"] == [[32], [33]],
                   "native architecture or answer projection changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
    states = {}
    with TemporaryDirectory(prefix=f".{output.name}-", dir=results) as scratch:
        sealed = Path(scratch)/"sealed"
        sealed.mkdir(mode=0o700)
        for arm in (("pretrained",) if seed == native.SEEDS[0] else ()) + native.ARMS:
            stack = LiveTokenStack(model, seed, arm)
            try:
                if arm != "pretrained":
                    native.require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"],
                                   "loaded native stack no longer starts from the frozen common fit")
                for age in (0,) if arm == "pretrained" else native.AGES:
                    key = "untouched" if arm == "pretrained" else f"{seed}:{arm}:{age}"
                    checkpoint = None
                    if arm != "pretrained":
                        weights, expected = banks[arm, age]
                        stack.modules.load_state_dict(weights, strict=True)
                        native.require(fingerprint(stack.modules.state_dict()) == expected, "adapter words changed before scoring")
                        checkpoint = pins[arm][str(age)]
                    scores = score_rows(model, stack, tokenizer, projection, rows)
                    if arm != "pretrained":
                        native.require(fingerprint(stack.modules.state_dict()) == expected, "native scoring changed frozen weights")
                    tape = sealed/f"{arm}-{age}.private.json"
                    native.write_once(tape, {"study": TAPE_STUDY, "run": key, "wire_sha256": args.wire_sha256,
                                              "checkpoint_sha256": checkpoint, "scores": scores})
                    with tape.open("rb") as handle:
                        pin = file_digest(handle, "sha256").hexdigest()
                    states[key] = {"tape_name": tape.name, "tape_sha256": pin, "checkpoint_sha256": checkpoint}
            finally:
                stack.reset()
                stack.close()
        native.require(native_precision() == native.REFERENCE_PRECISION, "native numeric path changed while scoring")
        native.write_once(sealed/"receipt.safe.json", {"study": RECEIPT_STUDY, "states": states, "seed": seed,
            "job_id": job, "array_job_id": array, "account": os.environ["SLURM_JOB_ACCOUNT"],
            "wire_sha256": args.wire_sha256, "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
            "source_lock_sha256": wire["source_lock_sha256"], "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
            "forward_count": len(states)*(len(rows)+2), "precision": native.REFERENCE_PRECISION, "views": len(rows),
            "owner_orientation_opened": False})
        native.require(not os.path.lexists(output), "another worker already sealed these results")
        sealed.rename(output)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ("root", "work", "stage", "runtime", "wire", "fit-authority"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("wire-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--seed", type=int, choices=native.SEEDS, required=True)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"Native HotpotQA bridge redaction stopped ({type(error).__name__}).") from None
