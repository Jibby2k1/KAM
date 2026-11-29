#!/usr/bin/env python3
"""Check earlier hidden states of the full selective-response readers on HPG."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch

from eval_kam_candidate_free_deletion import BATCH, project
from eval_kam_response_tail_flash import open_fixture
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_LAYOUTS
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_long_sparse import load_locked_tokenizer

PROTOCOL = "kam-response-window-device-prefix-parity-v1"
OBJECTIVE = "answer_and_abstention"
WIDE, WIDTH = (32, 256), 8192


def one_layout(model, stack, attention, rows):
    ids = sorted({r["id"] for r in rows}, key=lambda i: sha256((PROTOCOL + i).encode()).digest())[:BATCH // 2]
    lookup = {(r["id"], r["status"]): r["ids"] for r in rows}
    n = WIDTH - DECODE_CAP
    buffer = torch.zeros((BATCH, WIDTH), device="cuda", dtype=torch.long)
    buffer[:, :n] = torch.tensor([lookup[i, s] for i in ids for s in ("present", "missing")], device="cuda")
    mask = torch.ones_like(buffer, dtype=torch.bool)
    positions = torch.arange(WIDTH, device="cuda").expand(BATCH, -1).contiguous()
    stack.context(mask, False)
    ref, result, all_records = {}, {}, {}
    boundary = WIDTH

    def compare_layer(layer):
        def compare(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            assert hidden.shape == (BATCH, WIDTH, model.config.hidden_size)
            assert hidden.dtype == torch.bfloat16
            if layer not in ref:
                ref[layer] = hidden.detach().clone()
                return
            same = hidden.view(torch.int16) == ref[layer].view(torch.int16)
            earlier_diff = int((~same[:, :boundary]).sum())
            later_diff = int((~same[:, boundary:]).sum())
            result[layer] = {"earlier_values": same[:, :boundary].numel(), "earlier_different": earlier_diff,
                "later_values": same[:, boundary:].numel(), "later_different": later_diff}
        return compare

    handles = [module.register_forward_hook(compare_layer(i)) for i, module in enumerate(model.model.layers)]
    try:
        attention.mode = "protected"
        baseline = project(model, buffer, mask, positions, n - 1)
        assert len(ref) == model.config.num_hidden_layers
        for window in WIDE:
            boundary = WIDTH - window
            result = {}
            attention.mode = f"tail-{window}"
            compared = project(model, buffer, mask, positions, n - 1)
            assert len(result) == len(ref) and torch.isfinite(compared).all()
            all_records[str(window)] = {"layerwise": [result[i] for i in range(len(ref))],
                "response_logit_count": compared.numel(), "different_response_logits": int((baseline != compared).sum())}
    finally:
        for handle in handles:
            handle.remove()
    return {"case_ids": ids, "windows": all_records}


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    name, model, stack, attention, key = load_trained(root, source, work, index)
    _, lock = load_locked_tokenizer(root)
    result = {}
    with attention.installed():
        for layout in TAIL_LAYOUTS:
            manifest, rows = open_fixture(work, layout, lock)
            result[layout] = {"fixture_sha256": digest(manifest), **one_layout(model, stack, attention, rows)}
    write_json(work / f"response-window-prefix-{name}.json", key | {"protocol": PROTOCOL,
        "fit_protocol": key["protocol"], "width": WIDTH, "batch": BATCH, "data": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=[i for i, r in enumerate(RUNS) if r[1] == OBJECTIVE])
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index)
