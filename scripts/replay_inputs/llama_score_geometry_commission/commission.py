"""Generated-only Llama attention seam commissioning."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as functional

from kam_adapter_preservation import load_registered_model, model_identity


def commission(root):
    model_id, revision, _ = model_identity(root)
    model, _ = load_registered_model(root)
    assert model.config._attn_implementation == "sdpa"
    x = torch.randint(128, 2048, (2, 64), generator=torch.Generator().manual_seed(781113))
    x = x.cuda()
    stock_op = functional.scaled_dot_product_attention
    captured = []
    changed = []
    result = {}
    layers = (0, len(model.model.layers)//2, len(model.model.layers)-2)

    def install(tensors):
        def probe(query, key, value, *args, **kwargs):
            out = stock_op(query, key, value, *args, **kwargs)
            call = len(captured)
            captured.append((query, key, value, out, kwargs.get("scale")))
            if call in tensors:
                out = out.clone()
                out[0, 0, -1, 0] += tensors[call]
                changed.append(call)
            return out
        return probe

    def run(edits):
        captured.clear()
        changed.clear()
        with patch.object(functional, "scaled_dot_product_attention", install(edits)):
            logits = model(x, use_cache=False).logits.detach()
        assert len(captured) == len(model.model.layers)
        return logits

    with torch.inference_mode():
        bare = model(x, use_cache=False).logits.detach()
        stock = run({})
        assert torch.equal(stock, bare), "native no-op logits failed"
        for layer in layers:
            query, key, value, out, scale = captured[layer]
            q = query[0, 0, -1].double()
            k = key[0, 0].double()
            actual_scale = scale if scale is not None else q.numel()**-.5
            metric = torch.linspace(.5, 1.5, q.numel(), device=q.device, dtype=q.dtype)
            radial = -.5 * actual_scale * ((q - k).square() * metric).sum(dim=-1)
            expanded = actual_scale * ((k * (q * metric)).sum(dim=-1)
                                       - .5 * (k.square() * metric).sum(dim=-1))
            delta = radial.softmax(-1) - expanded.softmax(-1)
            result[layer] = {
                "context": k.shape[0],
                "width": q.numel(),
                "radial_probability_linf": delta.abs().max().item(),
                "unrounded_local_write_linf": (delta @ value[0, 0].double()).abs().max().item(),
            }
        for layer in layers:
            plus = run({layer: .25})
            minus = run({layer: -.25})
            assert changed == [layer], "layer-specific issue failed"
            assert torch.equal(plus[:, :-1], stock[:, :-1])
            assert torch.equal(minus[:, :-1], stock[:, :-1])
            assert torch.equal(plus[1], stock[1]) and torch.equal(minus[1], stock[1])
            assert not torch.equal(plus[0, -1], minus[0, -1])
            result[layer]["signed_nonzero_terminal"] = True
            result[layer]["causal_prefix_bits"] = True
        assert torch.equal(run({}), stock)
    return {"model_id": model_id, "revision": revision, "generated_only": True,
            "job": os.environ.get("SLURM_JOB_ID"), "stock_parity": True, "sites": result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--safe", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with args.safe.open("x") as out:
        result = commission(args.root)
        json.dump(result, out, sort_keys=True, allow_nan=False)
        out.write("\n")
