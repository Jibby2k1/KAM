"""Replay frozen HotpotQA score rows across all retained live-token checkpoints."""

from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from native_scores import HEADS, LAYERS, TOP_K, NativeScoreCapture
from run_native_canary import canary_orders, checksum, compare_checkpoint
from run_weight_observation import (
    AGES, ARCHIVE_SHA256, ARMS, FROZEN, SEEDS, admitted_weights, atomic_report, closed_scores,
    owner_dir, score_reference, signed_payload,
)


STUDY = "kam-hotpot-native-forward-geometry-development-v1"
CANARY_PIN = "70f2b83ba7b9fafb0e770b9ab26c6bad58a76883804bc875c4436c707bf1d49a"
CANARY_JOB = "54115323"


def validate_canary(path):
    canary = json.loads(signed_payload(path, CANARY_PIN))
    expected = {
        "study": "kam-hotpot-native-forward-geometry-canary-v1",
        "job": CANARY_JOB, "adapter_layer_indices": list(LAYERS),
        "captured_adapter_calls": 64, "captured_forward_calls": 16, "plain_forward_calls": 16,
        "raw_option_words_exact_off_on": True, "signed_archive_margin_words_exact_off_on": True,
        "native_legal_support_and_selected_words_exact": True, "frozen_adapter_state_exact": True,
        "case_scores_exported": False, "case_ids_exported": False, "source_owner_masks_opened": False,
        "source_archive_sha256": ARCHIVE_SHA256, "inputs_sha256": FROZEN.inputs,
        "input_manifest_sha256": FROZEN.input_manifest,
    }
    if any(canary.get(key) != value for key, value in expected.items()):
        raise ValueError("wrong authenticated on-device score canary")
    return canary


def packed_arrays(widths):
    if len(widths) == 0 or any(type(width) is not int or not TOP_K <= width < 32768 for width in widths):
        raise ValueError("the packed B1 score tape requires positive, int16-eligible widths")
    offsets = np.empty(len(widths) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(widths, dtype=np.int32, out=offsets[1:])
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("the physical token offsets do not fit the signed int32 tape")
    return {
        "offsets": offsets,
        "scores": np.empty((int(offsets[-1]), len(LAYERS), HEADS), dtype=np.float32),
        "top": np.empty((len(widths), len(LAYERS), HEADS, TOP_K), dtype=np.int16),
        "logits": np.empty((len(widths), 2), dtype=np.float32),
    }


def pack_one(arrays, index, capture, raw_logits):
    start, end = arrays["offsets"][index:index + 2]
    width = end - start
    if (capture.scores.shape != (1, len(LAYERS), HEADS, width)
            or capture.top_indices.shape != (1, len(LAYERS), HEADS, TOP_K)
            or not capture.legal_keys.all() or raw_logits.shape != (1, 2)
            or not torch.isfinite(raw_logits).all()):
        raise ValueError("the captured score tape differs from the complete unpadded B1 roster")
    arrays["scores"][start:end] = capture.scores[0].permute(2, 0, 1).cpu().numpy()
    arrays["top"][index] = capture.top_indices[0].to(torch.int16).cpu().numpy()
    arrays["logits"][index] = raw_logits[0].cpu().numpy()


@torch.inference_mode()
def replay_checkpoint(model, stack, tokenizer, projection, data, extremes, archived):
    from eval_kam_pretrained import next_logits, pad

    compare_checkpoint(model, stack, tokenizer, projection, data, extremes, archived)
    refs = closed_scores(archived, data)
    arrays = packed_arrays([len(row["ids"]) for row in data])
    observer = NativeScoreCapture(stack.modules)
    for index, (row, reference) in enumerate(zip(data, refs, strict=True)):
        tokens, mask = pad([row["ids"]], tokenizer.pad_token_id)
        with observer.installed(mask):
            logits, cache = next_logits(model, stack, tokens, mask, projection=projection)
        if cache is not None or observer.calls != (1,) * len(LAYERS):
            raise ValueError("invalid native B1 observation execution")
        score_reference(logits, row, reference)
        pack_one(arrays, index, observer.last, logits)
    stack.reset()
    return arrays


def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint

    owner_dir(args.stage)
    if os.environ.get("SLURM_ARRAY_TASK_ID") != str(SEEDS.index(args.seed)):
        raise ValueError("wrong fixed seed for this scheduler task")
    job = int(os.environ.get("SLURM_JOB_ID", "0"))
    if job < 1 or torch.cuda.get_device_name() != GPU:
        raise ValueError("the native replay must use an allocated RTX PRO 6000 device")
    canary = validate_canary(args.canary)
    archive = json.loads(gzip.decompress(signed_payload(args.archive, ARCHIVE_SHA256)))
    manifest = json.loads(signed_payload(args.work / "input-manifest.json", FROZEN.input_manifest))
    data = json.loads(signed_payload(args.work / "inputs.json", FROZEN.inputs))["retrieval"]
    identity = model_identity(args.root)[:2]
    if (len(data) != 384 or manifest["inputs_sha256"] != FROZEN.inputs or
            (manifest["model"], manifest["revision"]) != identity or manifest["tokenizer_sha256"] != FROZEN.tokenizer):
        raise ValueError("the registered development input and model no longer agree")
    signed_payload(args.root / "model" / "tokenizer.json", FROZEN.tokenizer)
    signed_payload(args.root / "model" / "tokenizer_config.json", FROZEN.tokenizer_config)
    extremes, widths = canary_orders(data)
    if list(widths) != canary["canary_width_extremes"]:
        raise ValueError("the fixed width canary and full roster disagree")
    destination = args.stage / f"forward-geometry-dev-{args.seed}"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("this seed already has an owner tape")
    temporary = Path(mkdtemp(prefix=f".forward-geometry-dev-{args.seed}.", dir=args.stage))
    if temporary.stat().st_mode & 0o777 != 0o700:
        raise ValueError("the score tape needs an owner-only temporary directory")
    model, tokenizer = load_registered_model(args.root)
    if (tuple(layers_for(model)) != LAYERS or model.lm_head.bias is not None or
            [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")] != [[32], [33]]):
        raise ValueError("the deployed adapter layout or answer alphabet changed")
    with torch.inference_mode():
        projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
        runs = {}
        for arm in ARMS:
            stack = LiveTokenStack(model, args.seed, arm)
            runs[arm] = {}
            try:
                for age in AGES:
                    state, prior = admitted_weights(args.work, archive, identity, args.seed, arm, age)
                    stack.modules.load_state_dict(state, strict=True)
                    del state
                    before = fingerprint(stack.modules.state_dict())
                    arrays = replay_checkpoint(model, stack, tokenizer, projection, data, extremes, prior["retrieval"])
                    if fingerprint(stack.modules.state_dict()) != before:
                        raise ValueError("the observation altered the archived weights")
                    name = f"{arm}-{age}.private.npz"
                    with (temporary / name).open("xb") as handle:
                        np.savez(handle, **arrays)
                    runs[arm][str(age)] = {"adapter_sha256": prior["adapter_sha256"],
                                          "tape_sha256": checksum(temporary / name)}
                    print(f"Verified passive development rows for {arm}, update {age}", flush=True)
            finally:
                stack.reset()
                stack.close()
    native = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": GPU,
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}
    if native != canary["native_precision"]:
        raise ValueError("the development replay and canary precision differ")
    atomic_report(temporary / "receipt.safe.json", {
        "study": STUDY, "job": str(job), "seed": args.seed, "matched_arms": list(ARMS), "ages": list(AGES),
        "layers": list(LAYERS), "head_count": HEADS, "questions": 192, "presentations": 384, "widths": list(widths),
        "source_archive_sha256": ARCHIVE_SHA256, "inputs_sha256": FROZEN.inputs,
        "input_manifest_sha256": FROZEN.input_manifest, "canary_sha256": CANARY_PIN,
        "source_manifest_sha256": checksum(args.stage / "SOURCE.sha256"),
        "development_protocol_sha256": checksum(Path(__file__).with_name("DEVELOPMENT_PROTOCOL.md")),
        "native_precision": native, "tapes": runs,
        "checkpoint_state_words_exact": True, "archive_margin_words_exact": True,
        "every_checkpoint_width_extremes_raw_option_words_exact": True,
        "held_input_opened": False, "owner_span_masks_opened": False, "raw_score_rows_exported": False,
    })
    temporary.rename(destination)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "work", "archive", "stage", "canary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
