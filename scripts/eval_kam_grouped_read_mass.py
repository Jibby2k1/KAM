#!/usr/bin/env python3
"""Move equal attention mass to evidence and matched background in one fixed read."""
import argparse
import math
from pathlib import Path

import torch

from audit_kam_natural_data import stable
from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_backbone_block_attention import BLOCK, QUERY_TILE, block_attention
from kam_direct_route_supervision import LAYERS, RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read


PROTOCOL = "kam-fixed-shortlist-group-mass-v1"
WIDTH = 8192
LAYER = 24
PER_STRATUM = 32
MASS = .05
ARMS = ("reference", "bridge", "neighbor")


def select(questions):
    return [
        q for group in (False, True)
        for q in sorted((q for q in questions if q["anchored_foil"] == group),
                        key=lambda q: stable(PROTOCOL + q["id"]))[:PER_STRATUM]
    ]


def conditional_mean(scores, values, allowed):
    active = allowed.any(dim=-1, keepdim=True)
    logits = scores.masked_fill(~allowed, -torch.inf)
    # Empty groups contribute zero to the corresponding matched intervention.
    logits = logits.masked_fill(~active, 0)
    return (logits.softmax(-1)[..., None] * values).sum(-2)


def matched_mass_changes(scores, values, retained, first, second, active):
    scores = scores.masked_fill(~retained, -torch.inf)
    weight = scores.softmax(-1)
    shares = tuple((weight * target).sum(-1) for target in (first, second))
    remaining = torch.minimum(1 - shares[0], 1 - shares[1]).clamp_min(0)
    delta_mass = torch.where(active, (remaining / 2).clamp_max(MASS), 0.)
    deltas = []
    for target in (first, second):
        inside = conditional_mean(scores, values, target)
        outside = conditional_mean(scores, values, retained & ~target)
        deltas.append(delta_mass[..., None] * (inside - outside))
    reference = (weight[..., None] * values).sum(-2)
    return reference, deltas, delta_mass, shares


def final_row_intervention(q, k, v, routes, target, scaling):
    batch, heads, tokens, dim = q.shape
    blocks = tokens // BLOCK
    assert tokens == blocks * BLOCK and tokens % QUERY_TILE == 0
    final = routes[..., -1, :].long()
    valid_block = (final >= 0) & (final < blocks)
    candidate = (final[..., None] == target).any(-1) & valid_block
    distance = (final[..., None] - target).abs().amin(-1)
    priority = distance * blocks + final
    optional = (final > 0) & (final < blocks - 2) & valid_block & ~candidate
    order = priority.masked_fill(~optional, torch.iinfo(torch.int64).max).argsort(dim=-1, stable=True)
    rank = order.argsort(-1)
    matches = candidate.sum(-1)
    neighbor = (rank < matches[..., None]) & optional
    active = (matches > 0) & (matches == neighbor.sum(-1))

    position = (final[..., None] * BLOCK + torch.arange(BLOCK, device=q.device)).flatten(-2)
    keep = (position >= 0) & (position < tokens)
    position = position.clamp(0, tokens - 1)
    group = (torch.arange(heads, device=q.device) // (heads // k.size(1)))[None, :, None]
    row = torch.arange(batch, device=q.device)[:, None, None]
    keys = k[row, group, position].float()
    values = v[row, group, position].float()
    scores = (q[:, :, -1, None, :].float() * keys).sum(-1) * (scaling if scaling is not None else 1 / math.sqrt(dim))
    groups = [mask[..., None].expand(*mask.shape, BLOCK).flatten(-2) for mask in (candidate, neighbor)]
    ref, changes, mass, shares = matched_mass_changes(scores, values, keep, *groups, active)
    return ref, changes, mass, shares, matches, active


class GroupedAttention(WindowAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if module.layer_idx not in LAYERS:
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        assert self.mode == "protected" and mask is None and not dropout and module.is_causal
        result, route = block_attention(q, k, v, scaling, keep_first=True, record_routes=True)
        self.routes[module.layer_idx] = route[..., -1, :].detach().clone()
        if module.layer_idx == LAYER:
            assert q.size(-2) == WIDTH and k.size(-2) == WIDTH
            base, changes, mass, shares, hits, active = final_row_intervention(q, k, v, route, self.target, scaling)
            error = base - result[:, -1].float()
            relative_rms = error.square().mean().sqrt() / base.square().mean().sqrt().clamp_min(1.e-8)
            self.audit = {"retained_bridge_heads": int((hits > 0).sum()), "matched_heads": int(active.sum()),
                "mean_added_mass_active_heads": float(mass.sum() / active.sum().clamp_min(1)),
                "mean_bridge_mass_active_heads": float((shares[0] * active).sum() / active.sum().clamp_min(1)),
                "mean_neighbor_mass_active_heads": float((shares[1] * active).sum() / active.sum().clamp_min(1)),
                "max_explicit_read_abs_error": float(error.abs().max()), "explicit_read_relative_rms": float(relative_rms)}
            if self.intervention != "reference":
                change = changes[ARMS.index(self.intervention) - 1]
                final = result[:, -1].clone()
                result[:, -1] = (final.float() + change).to(final.dtype)
                self.audit["changed_head_outputs"] = int((result[:, -1] != final).any(-1).sum())
        return result, None


@torch.inference_mode()
def run(root, source, work, index, *, pilot=False):
    assert torch.cuda.get_device_name() == GPU
    name, keys, adapter, model, stack, proj, attention = load_updated(
        root, source, work, index, GroupedAttention, position_train=True)
    folder = work / "direct-route-position"
    manifest = folder / "manifest.json"
    positions, prompts = read(manifest), folder / f"position-{WIDTH}.json"
    frozen = positions["fixture"][str(WIDTH)]
    assert frozen["sha256"] == digest(prompts)
    original = read(prompts)["shifted"]
    pairs = {a["id"]: [a, b] for a, b in zip(original[::2], original[1::2], strict=True)
             if a["id"] == b["id"] and (a["expected"], b["expected"]) == (0, 1)}
    upstream = work / f"position-eval-{name}.json"
    frozen_eval = read(upstream)
    assert frozen_eval["adapter_sha256"] == adapter
    assert frozen_eval["positions"]["fixture_sha256"] == digest(manifest)
    recorded = frozen_eval["positions"]["outcomes"][str(WIDTH)]["protected"]["shifted"]["retrieval"]
    reference = {(r["id"], r["expected"]): r["margin"] for r in recorded}
    selected = select(frozen["questions"])
    assert len(selected) == 2 * PER_STRATUM
    if pilot:
        selected = selected[:4] + selected[PER_STRATUM:PER_STRATUM + 4]
    attention.mode = "protected"
    reports = []
    with attention.installed():
        for case in selected:
            q = case["id"]
            attention.target = torch.tensor(case["bridge_blocks"]["shifted"], device="cuda")
            assert all(0 < b < WIDTH // BLOCK - 2 for b in case["bridge_blocks"]["shifted"])
            scores, audits, route_parity = {}, {}, {}
            routes0 = None
            for label in ARMS:
                attention.intervention, attention.routes = label, {}
                scores[label] = retrieval_score(model, stack, proj, {"retrieval": pairs[q]}, context=WIDTH)
                audits[label] = attention.audit
                assert audits[label]["explicit_read_relative_rms"] <= .03
                assert set(attention.routes) == set(LAYERS)
                if routes0 is None:
                    routes0 = attention.routes
                route_parity[label] = all(torch.equal(attention.routes[l], routes0[l]) for l in LAYERS)
                assert route_parity[label]
            assert all(r["margin"] == reference[q, r["expected"]] for r in scores["reference"])
            assert audits["bridge"]["matched_heads"] == audits["neighbor"]["matched_heads"]
            assert audits["bridge"]["mean_added_mass_active_heads"] == audits["neighbor"]["mean_added_mass_active_heads"]
            reports.append({"id": q, "linked": case["anchored_foil"], "routes_preserved": route_parity,
                            "audits": audits, "scores": scores})
    assert any(r["audits"]["reference"]["matched_heads"] for r in reports)
    assert all(any(r["audits"][label]["changed_head_outputs"] for r in reports) for label in ARMS[1:])
    destination = work / f"grouped-read-{name}{'-pilot' if pilot else ''}.json"
    write_json(destination, keys | {"protocol": PROTOCOL, "adapter_sha256": adapter, "layer": LAYER,
              "width": WIDTH, "pilot": pilot, "fixture_sha256": digest(manifest),
              "matched_reference_sha256": digest(upstream), "reports": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index, pilot=args.pilot)
