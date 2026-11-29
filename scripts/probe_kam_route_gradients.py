#!/usr/bin/env python3
"""Compare the endpoint and direct block-selection gradients on training prompts."""
import argparse
from itertools import accumulate
from pathlib import Path

import torch

from audit_kam_natural_data import stable
from eval_kam_backbone_shortlist import load
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import BLOCK, GROUP, QUERY_TILE, block_routes
from kam_evidence_loss import choice_loss
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import GRADIENT_PROTOCOL as PROTOCOL, LAYERS
from kam_sparse_adapter_training import SparseTrainingAttention
from prepare_kam_evidence_loss import read

def final_tile_proxy(q, k):
    width = q.size(-2)
    assert width == k.size(-2) and width % BLOCK == 0 and BLOCK % GROUP == 0
    last_tile = ((width - 1) // QUERY_TILE) * QUERY_TILE
    first_ineligible = last_tile // BLOCK - 1
    with torch.autocast(q.device.type, enabled=False):
        mean_keys = k.unflatten(-2, (width // GROUP, GROUP)).float().mean(-2).to(k.dtype)
        grouped = mean_keys.repeat_interleave(q.size(1) // k.size(1), dim=1).float()
        dots = (q[:, :, last_tile:last_tile + 1].float() @ grouped.transpose(-1, -2)).squeeze(-2)
    proxies = dots.unflatten(-1, (width // BLOCK, BLOCK // GROUP)).amax(-1)
    # Current, preceding and first blocks already have protected slots.
    return proxies[..., 1:first_ineligible] * q.size(-1) ** -.5


class RouteGradientAttention(SparseTrainingAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if module.layer_idx in LAYERS:
            proxies = final_tile_proxy(q, k)
            positive = proxies.index_select(-1, self.positives - 1)
            self.losses[module.layer_idx] = (proxies.logsumexp(-1) - positive.logsumexp(-1)).mean()
            with torch.no_grad():
                routes = block_routes(q.detach(), k.detach(), keep_first=True)[..., -1, :]
                self.hits[module.layer_idx] = float((routes[..., None] == self.positives).any(dim=(-1, -2)).float().mean())
        return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)


def gradient_geometry(first, second):
    a = torch.cat([t.float().flatten() for t in first])
    b = torch.cat([t.float().flatten() for t in second])
    product, n1, n2 = (float(x) for x in (torch.dot(a, b), a.norm(), b.norm()))
    return {"inner_product": product, "endpoint_norm": n1, "route_norm": n2,
            "cosine": product / (n1 * n2) if n1 > 0 and n2 > 0 else None}


def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    seed = SEEDS[index]
    fit, audit, inputs = (work / n for n in ("evidence-manifest.json", "bridge-block-audit.json", "evidence-inputs.json"))
    manifest, labels = map(read, (fit, audit))
    assert labels["training_manifest_sha256"] == digest(fit) and manifest["input_sha256"] == digest(inputs)
    observations = labels["questions"]
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, RouteGradientAttention)
    stack.backend("explicit")
    stack.context(None, False)
    attention.mode = "protected"
    params = list(stack.modules.parameters())
    boundaries = [0, *accumulate(len(list(module.parameters())) for module in stack.modules)]
    assert boundaries[-1] == len(params)
    selected = set()
    ordered = sorted(observations, key=lambda q: stable(PROTOCOL + q))
    for linked in (True, False):
        chosen = [q for q in ordered if observations[q]["linked"] == linked
                  and observations[q]["whole_mention_outside_first"]][:4]
        assert len(chosen) == 4
        selected.update(chosen)
    rows = read(inputs)
    data = [r for r in rows if r["id"] in selected]
    assert len(data) == 16
    reports = []
    with attention.installed():
        for r in data:
            expected = r["expected"]
            attention.losses, attention.hits = {}, {}
            kept = [b for b in observations[r["id"]]["blocks"] if b > 0]
            assert kept and max(kept) < 62
            attention.positives = torch.tensor(kept, device="cuda", dtype=torch.long)
            tokens = torch.tensor([r["ids"]], device="cuda")
            target = torch.tensor([expected], device="cuda")
            endpoint = choice_loss(model, projection, tokens, target)
            assert set(attention.losses) == set(LAYERS) == set(attention.hits)
            route = torch.stack(list(attention.losses.values())).mean()
            a = torch.autograd.grad(endpoint, params, retain_graph=True, allow_unused=False)
            b = torch.autograd.grad(route, params, allow_unused=True, materialize_grads=True)
            assert all(torch.isfinite(t).all() for t in (*a, *b))
            groups = [gradient_geometry(a[i:j], b[i:j]) for i, j in zip(boundaries[:-1], boundaries[1:], strict=True)]
            reports.append({"id": r["id"], "family": r["family"], "expected": expected,
                "linked": observations[r["id"]]["linked"], "route_hit_by_layer": attention.hits,
                "endpoint_loss": float(endpoint.detach()), "route_loss": float(route.detach()),
                "gradient": gradient_geometry(a, b), "adapter_groups": groups})
    write_json(
        work / f"route-gradient-{seed}.json", {"protocol": PROTOCOL, "gpu": GPU, "seed": seed, "layers": list(LAYERS),
        "checkpoint_sha256": checkpoint, "training_manifest_sha256": digest(fit), "bridge_audit_sha256": digest(audit),
        "observations": reports})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("index", type=int, choices=range(len(SEEDS)))
    a = p.parse_args()
    run(a.root, a.source, a.work, a.index)
