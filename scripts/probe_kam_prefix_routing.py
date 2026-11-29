#!/usr/bin/env python3
"""Audit protected Triton route and output prefix invariance on synthetic BF16 inputs."""
import argparse
from pathlib import Path

import torch

from kam_backbone_block_attention import BLOCK, BUDGET, HEAD_DIM, QUERY_TILE, block_attention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-prefix-routing-audit-v1"
CASES = ((511, 1039, False), (617, 933, False), (4093, 8192, False), (4093, 8192, True))


def layout(routes, width):
    tiles = torch.arange(routes.size(-2), device=routes.device)
    current = tiles * QUERY_TILE // BLOCK
    active = torch.arange(BUDGET, device=routes.device) < (current + 1).unsqueeze(-1)
    valid = (routes >= 0) & (routes <= current.unsqueeze(-1))
    assert bool((valid | ~active).all())
    assert bool((routes[..., 0] == current).all())
    assert bool(((routes[..., 1] == current - 1) | (current == 0)).all())
    assert bool(((routes == 0) & active).any(dim=-1).all())
    earlier = (routes[..., None] == routes[..., None, :]).tril(-1)
    assert bool((~(earlier & active[..., None] & active[..., None, :])).all())
    assert routes.size(-2) == (width + QUERY_TILE - 1) // QUERY_TILE
    return routes.masked_fill(~active, -1)


def sample_tensors(length, ties):
    def sample(heads):
        return torch.randn((1, length, heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda").transpose(1, 2)

    q, k, v = sample(32), sample(8), sample(8)
    if ties:
        q.zero_()
        k.zero_()
    return q, k, v


def check(prefix, full, ties, dispatch):
    q, k, v = sample_tensors(full, ties)

    def score(*states):
        out, routes = block_attention(*states, keep_first=True, record_routes=True, dispatch_proxy=dispatch)
        valid = layout(routes, states[0].size(-2))
        assert bool(torch.isfinite(out).all())
        return out, valid

    reference, routes = score(q, k, v)
    for state in (q, k, v):
        state[..., prefix:, :].normal_(mean=1., std=.5)
    altered, altered_routes = score(q, k, v)
    short, short_routes = score(*(s[..., :prefix, :] for s in (q, k, v)))
    tiles = short_routes.size(-2)
    prefix_routes = routes[..., :tiles, :]
    prefix_out = reference[:, :prefix]
    return {"prefix_tokens": prefix, "full_tokens": full, "score_ties": ties, "dispatch": dispatch,
            "prefix_route_slots": prefix_routes.numel(),
            "suffix_edit_route_differences": int((prefix_routes != altered_routes[..., :tiles, :]).sum()),
            "truncated_route_differences": int((prefix_routes != short_routes).sum()),
            "suffix_edit_output_max_abs": float((prefix_out.float() - altered[:, :prefix].float()).abs().max()),
            "truncated_output_max_abs": float((prefix_out.float() - short.float()).abs().max())}


@torch.inference_mode()
def run(output):
    assert torch.cuda.get_device_name() == GPU
    torch.manual_seed(731279)
    rows = [check(prefix, width, ties, dispatch)
            for prefix, width, ties in CASES for dispatch in (False, True)]
    write_json(output, {"protocol": PROTOCOL, "gpu": GPU, "torch": str(torch.__version__), "cases": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
