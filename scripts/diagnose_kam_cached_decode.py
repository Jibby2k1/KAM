#!/usr/bin/env python3
"""Localize the model-level cached decode fidelity failure on frozen prompts."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_full_cached_decode import POLICIES, PROTOCOL as PARENT, Session, diff
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import QUERY_TILE, block_attention
from kam_cached_protected_decode import FlashCache, ProtectedCache
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-decode-layer-attribution-v1"
BATCH, WIDTH, STEPS, GROUPS = 4, 8192, 64, 2
START = WIDTH - STEPS


def statistics(expected, observed):
    assert observed.shape == expected.shape
    error = (observed.float() - expected.float()).abs()
    return torch.stack(((error != 0.).count_nonzero().float(), error.amax(), error.mean()))


def route_statistics(expected, observed):
    assert observed.shape == expected.shape
    return torch.stack(((observed != expected).any(-1).count_nonzero().float(),
                        (observed.sort().values != expected.sort().values).any(-1).count_nonzero().float()))


class Reference(WindowAttention):
    def __init__(self, model, mode):
        super().__init__(model)
        self.mode = mode
        self.layers = {}

    def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        if self.mode == "protected":
            assert mask is None and not dropout and module.is_causal
            expected, routes = block_attention(q, k, v, scaling, keep_first=True, record_routes=True)
            cache = ProtectedCache(q, k, v, START)
        else:
            expected, _ = super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
            routes = None
            cache = FlashCache(k, v, START)

        output, route_stats = [], []
        for position in range(START, WIDTH):
            observed = cache.step(q[:, :, position], k[:, :, position], v[:, :, position], position)
            output.append(statistics(expected[:, position], observed))
            if routes is not None and position % QUERY_TILE == 0:
                tile = position // QUERY_TILE
                route_stats.append(route_statistics(routes[:, :, tile], cache.routes[:, :, tile]))
        self.layers[module.layer_idx] = {
            "qkv": tuple(t[:, :, START:].clone() for t in (q, k, v)),
            "attention": expected[:, START:].clone(),
            "routes": routes[:, :, START // QUERY_TILE:].clone() if routes is not None else None,
            "fixed_qkv_attention": torch.stack(output).tolist(),
            "fixed_qkv_routes": torch.stack(route_stats).tolist() if route_stats else [],
        }
        return expected, None


def trace(model, stack, mode, tokens):
    reference = Reference(model, mode)
    session = Session(model, stack, WIDTH)
    with reference.installed():
        stack.context(None, False)
        hidden = model.model(input_ids=tokens, position_ids=session.positions,
                             use_cache=False).last_hidden_state
    expected = torch.stack([model.lm_head(hidden[:, i:i+1])[:, 0].float()
                            for i in range(START-1, WIDTH)], dim=1)
    del hidden

    call = session.backbone.forward
    replay = {i: {"q": [], "k": [], "v": [], "attention": [], "routes": []}
              for i in range(len(model.model.layers))}

    def capture(module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        observed, weights = call(module, q, k, v, mask, dropout, scaling, **kwargs)
        position = session.backbone.position
        if position is not None:
            layer = module.layer_idx
            index = position - START
            target, record = reference.layers[layer], replay[layer]
            for name, a, b in zip(("q", "k", "v"), target["qkv"], (q, k, v), strict=True):
                record[name].append(statistics(a[:, :, index], b[:, :, 0]))
            record["attention"].append(statistics(target["attention"][:, index], observed[:, 0]))
            if target["routes"] is not None and position % QUERY_TILE == 0:
                tile = position // QUERY_TILE
                actual = session.backbone.cache[layer].routes[:, :, tile]
                record["routes"].append(route_statistics(target["routes"][:, :, index // QUERY_TILE], actual))
        return observed, weights

    session.backbone.forward = capture
    with session.installed():
        prefix, state = session.prefill(mode, tokens, START)
        replayed = session.decode(mode, tokens, state, START, WIDTH, audit=True)
    session.clear()
    observed = torch.cat((prefix[:, None], replayed), dim=1)
    result = {}
    for layer, row in replay.items():
        out = {k: torch.stack(v).tolist() if v else [] for k, v in row.items()}
        out |= {k: reference.layers[layer][k] for k in ("fixed_qkv_attention", "fixed_qkv_routes")}
        result[str(layer)] = out
    return {"vocabulary": diff(expected, observed), "layers": result}


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    manifest = work / "transfer-manifest.json"
    fixture = work / f"transfer-{WIDTH}.json"
    assert read(manifest)["fixture"][str(WIDTH)]["sha256"] == digest(fixture)
    parent = work / "full-cached-decode-4x8192.json"
    previous = read(parent)
    ix = RUNS.index((SEEDS[0], "evidence"))
    _, info, model, stack, _, _ = load_checkpoint(root, source, work, ix)
    assert previous["protocol"] == PARENT and previous["shape"] == [BATCH, WIDTH]
    assert previous["adapter_sha256"] == info["adapter_sha256"]
    assert previous["fixture_sha256"] == digest(manifest)
    prompts = read(fixture)["retrieval"][:BATCH*GROUPS]
    tokens = torch.tensor([row["ids"] for row in prompts[index*BATCH:(index+1)*BATCH]], device="cuda")
    with mixed_precision():
        results = {mode: trace(model, stack, mode, tokens) for mode in POLICIES}
    for mode, record in results.items():
        original = previous["results"]["checks"][mode][index][0]
        for metric in ("matched_tokens", "confident_disagreements"):
            assert record["vocabulary"][metric] == original[metric]
    write_json(work / f"decode-layer-attribution-{index}.json", info | {
        "protocol": PROTOCOL, "parent_result_sha256": digest(parent), "probe_group": index,
        "source_sha256": digest(Path(__file__)), "positions": [START, WIDTH], "results": results,
        "element_metrics": ["changed", "max_abs", "mean_abs"],
        "route_metrics": ["changed_ordered", "changed_set"],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        p.add_argument(key, type=Path)
    p.add_argument("index", type=int, choices=range(GROUPS))
    a = p.parse_args()
    run(a.root, a.source, a.work, a.index)
