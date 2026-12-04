"""Check exact archived HotpotQA replay with the native forward score observer."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import torch

from native_scores import HEADS, LAYERS, TOP_K, NativeScoreCapture, verify_option_logits
from run_weight_observation import (
    ARCHIVE_SHA256, ARMS, ENDPOINTS, FROZEN, SEEDS, admitted_weights, atomic_report, axis_canary,
    closed_scores, groups_for, owner_dir, score_reference, signed_payload,
)


STUDY = "kam-hotpot-native-forward-geometry-canary-v1"
SEED = SEEDS[0]
FILE = f"forward-geometry-canary-{SEED}.safe.json"


def canary_orders(data):
    pairs = groups_for(data)
    if Counter(pair[0]["cohort"] for pair in pairs.values()) != {"linked": 96, "unlinked": 96}:
        raise ValueError("the archived HotpotQA source lost its fixed strata")
    endpoints, widths = axis_canary(data)
    families = tuple(data[i]["id"] for i in endpoints)
    if len(set(families)) != 2:
        raise ValueError("shortest and longest archived presentations must come from distinct families")
    ordinals = tuple(index for family in families
                     for index, row in enumerate(data) if row["id"] == family)
    if len(ordinals) != 4 or any(min(TOP_K, len(data[index]["ids"])) != TOP_K for index in ordinals):
        raise ValueError("the width canary requires both orders and four legal keys for each family")
    return ordinals, widths


@torch.inference_mode()
def compare_checkpoint(model, stack, tokenizer, projection, data, ordinals, archived):
    from eval_kam_pretrained import next_logits, pad

    reference = closed_scores(archived, data)
    observer = NativeScoreCapture(stack.modules)
    by_layer = Counter()
    for index in ordinals:
        row = data[index]
        tokens, mask = pad([row["ids"]], tokenizer.pad_token_id)
        width = len(row["ids"])
        if tokens.shape != (1, width) or mask.shape != tokens.shape or mask.dtype != torch.bool or not mask.all():
            raise ValueError("the parity canary needs the original unpadded batch-one shape")
        stack.reset()
        plain, cache = next_logits(model, stack, tokens, mask, projection=projection)
        if cache is not None:
            raise ValueError("the registered archive replay unexpectedly returned a cache")
        score_reference(plain, row, reference[index])
        stack.reset()
        with observer.installed(mask):
            observed, cache = next_logits(model, stack, tokens, mask, projection=projection)
        if cache is not None:
            raise ValueError("native score observation unexpectedly returned a cache")
        verify_option_logits(plain, observed)
        score_reference(observed, row, reference[index])
        capture = observer.last
        if (capture is None or observer.calls != (1,) * len(LAYERS)
                or capture.scores.shape != (1, len(LAYERS), HEADS, width)
                or capture.top_indices.shape != (1, len(LAYERS), HEADS, TOP_K)
                or not torch.equal(capture.legal_keys, mask)):
            raise ValueError("the observer did not capture every registered final-query score row")
        by_layer.update(dict(zip(LAYERS, observer.calls, strict=True)))
    stack.reset()
    return by_layer


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint

    owner_dir(args.stage)
    destination = args.stage / FILE
    if destination.exists() or destination.is_symlink():
        raise ValueError("the archived native parity canary needs a fresh output")
    job = os.environ.get("SLURM_JOB_ID", "")
    if re.fullmatch(r"[1-9][0-9]*", job) is None or torch.cuda.get_device_name() != GPU:
        raise ValueError("the archived parity canary uses the original HPG RTX PRO 6000 GPU")
    archive = json.loads(gzip.decompress(signed_payload(args.archive, ARCHIVE_SHA256)))
    manifest = json.loads(signed_payload(args.work / "input-manifest.json", FROZEN.input_manifest))
    data = json.loads(signed_payload(args.work / "inputs.json", FROZEN.inputs))["retrieval"]
    identity = model_identity(args.root)[:2]
    if (manifest["protocol"] != "kam-live-token-transfer-v1" or manifest["inputs_sha256"] != FROZEN.inputs
            or manifest["tokenizer_sha256"] != FROZEN.tokenizer or (manifest["model"], manifest["revision"]) != identity):
        raise ValueError("the model and paired input manifest differ from the historical reader")
    ordinals, widths = canary_orders(data)
    signed_payload(args.root / "model" / "tokenizer.json", FROZEN.tokenizer)
    signed_payload(args.root / "model" / "tokenizer_config.json", FROZEN.tokenizer_config)
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_registered_model(args.root)
    alphabet = [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if alphabet != [[32], [33]] or model.lm_head.bias is not None or tuple(layers_for(model)) != LAYERS:
        raise ValueError("the native A/B projection or four installed layer indices changed")
    projection = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))

    arms, calls = {}, Counter()
    for arm in ARMS:
        stack = LiveTokenStack(model, SEED, arm)
        arms[arm] = {}
        try:
            for age in ENDPOINTS:
                state, prior = admitted_weights(args.work, archive, identity, SEED, arm, age)
                stack.modules.load_state_dict(state, strict=True)
                del state
                before = fingerprint(stack.modules.state_dict())
                calls.update(compare_checkpoint(model, stack, tokenizer, projection, data, ordinals, prior["retrieval"]))
                if fingerprint(stack.modules.state_dict()) != before:
                    raise ValueError("capturing native scores changed the frozen checkpoint")
                arms[arm][str(age)] = {"adapter_sha256": prior["adapter_sha256"]}
        finally:
            stack.reset()
            stack.close()

    forwards_per_mode = len(ARMS) * len(ENDPOINTS) * len(ordinals)
    if dict(calls) != dict.fromkeys(LAYERS, forwards_per_mode):
        raise ValueError("the canary did not cover every family order, endpoint, arm, and adapter layer")
    torch.cuda.synchronize()
    receipt = {
        "study": STUDY, "phase": "archived_input_parity", "job": job, "seed": SEED,
        "model": identity[0], "revision": identity[1], "arms": arms, "ages": list(ENDPOINTS),
        "adapter_layer_indices": list(LAYERS), "heads_per_layer": HEADS, "top_k": TOP_K,
        "batch_size": 1, "canary_families": 2, "orders_per_family": 2, "canary_width_extremes": list(widths),
        "plain_forward_calls": forwards_per_mode, "captured_forward_calls": forwards_per_mode,
        "captured_adapter_calls": calls.total(), "captured_calls_by_layer": dict(calls),
        "raw_option_words_exact_off_on": True, "signed_archive_margin_words_exact_off_on": True,
        "native_legal_support_and_selected_words_exact": True, "frozen_adapter_state_exact": True,
        "case_scores_exported": False, "case_ids_exported": False, "source_owner_masks_opened": False,
        "source_archive_sha256": ARCHIVE_SHA256, "inputs_sha256": FROZEN.inputs,
        "input_manifest_sha256": FROZEN.input_manifest, "tokenizer_sha256": FROZEN.tokenizer,
        "tokenizer_config_sha256": FROZEN.tokenizer_config,
        "source_manifest_sha256": checksum(args.stage / "SOURCE.sha256"),
        "source_protocol_sha256": checksum(Path(__file__).with_name("SOURCE_PROTOCOL.md")),
        "historical_source_manifest_sha256": checksum(args.archive.parent / "SOURCE.sha256"),
        "historical_evaluator_manifest_sha256": checksum(args.archive.parent / "EVALUATOR.sha256"),
        "native_precision": {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": GPU,
                             "float32_matmul_precision": torch.get_float32_matmul_precision(),
                             "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
    }
    atomic_report(destination, receipt)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "work", "archive", "stage"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
