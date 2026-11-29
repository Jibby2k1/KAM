#!/usr/bin/env python3
"""Isolate the 4x4096 adapted eager discrepancy before CUDA graph capture."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmark_kam_prefill_graph import TunedAttention, unpadded_dispatch
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-prefill-graph-fidelity-v1"


def differences(left, right):
    changed = int((left != right).sum())
    return {"changed": changed, "values": left.numel(),
            "max_abs_delta": float((left.float()-right.float()).abs().max())}


def evaluate_case(model, stack, projection, attention, sample):
    mask = torch.ones_like(sample, dtype=torch.bool)
    position_dynamic = (mask.long().cumsum(-1) - 1).clamp_min(0)
    position_static = torch.arange(sample.size(1), device="cuda").unsqueeze(0).expand_as(sample).contiguous()
    assert torch.equal(position_dynamic, position_static)
    steps = ("same_dispatch_no_model_mask", "same_dispatch_no_stack_mask", "same_dispatch_unmasked",
             "capture_dispatch_unmasked")
    rows = {}

    def path(model_mask, stack_mask, positions, capture_dispatch):
        captured = []
        def hook(_layer, _input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden[:, 31::128].clone())
        handles = [layer.register_forward_hook(hook) for layer in model.model.layers]
        install = unpadded_dispatch(model, attention) if capture_dispatch else attention.installed()
        try:
            with install, mixed_precision():
                stack.context(stack_mask, False)
                states = model.model(input_ids=sample, attention_mask=model_mask,
                                     position_ids=positions, use_cache=False).last_hidden_state
                full = F.linear(states[:, -1:, :], projection)[:, 0].float()
                squeezed = F.linear(states[:, -1], projection).float()
        finally:
            for handle in handles:
                handle.remove()
        return full, squeezed, states[:, -1].clone(), captured

    with attention.installed():
        archived_form = next_logits(model, stack, sample, mask, projection=projection)[0]
    before, alternative, hidden, layers = path(mask, mask, position_dynamic, False)
    repeated, _, repeated_hidden, repeated_layers = path(mask, mask, position_dynamic, False)
    rows["projection_shape_from_reference_hidden"] = differences(before, alternative)
    rows["reference_original_stdout"] = differences(archived_form, before)
    rows["reference_repeated"] = {
        "logits": differences(before, repeated), "hidden": differences(hidden, repeated_hidden),
        "layers": [differences(a,b) for a,b in zip(layers,repeated_layers,strict=True)],
    }
    for label, args in zip(steps, ((None,mask,position_dynamic,False),
                                  (mask,None,position_dynamic,False),
                                  (None,None,position_static,False),
                                  (None,None,position_static,True)), strict=True):
        logits, squeezed, current, trace = path(*args)
        rows[label] = {
            "logits": differences(before, logits), "squeezed_logits": differences(before, squeezed),
            "projection_shape": differences(logits, squeezed), "hidden": differences(hidden, current),
            "layers": [differences(a,b) for a,b in zip(layers,trace,strict=True)],
        }
    return rows


@torch.inference_mode()
def run(root,source,work):
    assert torch.cuda.get_device_name() == GPU
    schedule = work/"sparse-kernel-calibration.json"
    manifest = work/"transfer-manifest.json"
    inputs = work/"transfer-4096.json"
    assert read(manifest)["fixture"]["4096"]["sha256"] == digest(inputs)
    index = RUNS.index((SEEDS[0],"evidence"))
    _,info,model,stack,projection,_ = load_checkpoint(root,source,work,index)
    attention = TunedAttention(model)
    attention.config = read(schedule)["selected"]["4x4096"]
    data = read(inputs)["retrieval"][:8]
    batches = [torch.tensor([r["ids"] for r in data[i:i+4]],device="cuda") for i in range(0,8,4)]
    output = {}
    for policy in ("tuned","flash"):
        attention.mode = policy
        output[policy] = [evaluate_case(model,stack,projection,attention,tokens) for tokens in batches]
    write_json(work/"prefill-graph-fidelity.json", info | {"protocol":PROTOCOL,"shape":"4x4096",
        "fixture_sha256":digest(manifest),"config_sha256":digest(schedule),"config":attention.config,
        "results":output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.root,args.source,args.work)
