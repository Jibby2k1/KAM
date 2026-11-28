#!/usr/bin/env python3
"""Measure repeated shortlist materializations on pretrained causal routes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_kam_omitted_attention import (
    BLOCK, BOOKS, CONTEXT, GROUP, REVISION, SLOTS, TILE, WEIGHTS, dataset, load_model, means,
    observe_dense, protected_blocks, sha, write_json,
)

PROTOCOL = "kam-pretrained-route-reuse-v1"


def assess_routes(query, key, *, kv_group):
    positions = torch.arange(SLOTS * BLOCK, key.size(1), TILE)
    current = positions // BLOCK
    routes = protected_blocks(query[:, positions], means(key, GROUP), current)
    assert (routes.sum(dim=-1) == SLOTS).all()
    bits = routes.numpy()
    chosen = np.broadcast_to(np.arange(bits.shape[-1]), bits.shape)[bits].reshape(*bits.shape[:-1], SLOTS)
    heads, tiles = bits.shape[:2]
    assert kv_group > 0 and heads % kv_group == 0 and tiles % 2 == 0
    same_block = chosen[:, ::2] == chosen[:, 1::2]
    same_values = {(head // kv_group, *route) for head, paths in enumerate(chosen) for route in paths}
    same_head = sum(len({tuple(row) for row in paths}) for paths in chosen)
    shared = np.logical_and(bits[:, :-1], bits[:, 1:]).sum(axis=-1)
    flexible = bits.copy()
    flexible[..., 0] = False
    for i, block in enumerate(current.tolist()):
        flexible[:, i, block - 1:block + 1] = False
    assert (flexible.sum(axis=-1) == SLOTS - 3).all()
    common_flexible = np.logical_and(flexible[:, ::2], flexible[:, 1::2]).sum(axis=-1)
    return {
        "head_tiles": heads * tiles,
        "unique_kv_route_lists": len(same_values),
        "unique_same_head_route_lists": same_head,
        "same_block_tile_pairs": int(common_flexible.size),
        "same_block_exact_repeats": int(same_block.all(axis=-1).sum()),
        "same_block_flexible_overlap": np.bincount(common_flexible.flatten(), minlength=SLOTS - 2).tolist(),
        "all_neighbor_overlap": np.bincount(shared.flatten(), minlength=SLOTS + 1).tolist(),
    }


def audit(model, tokens):
    result = {}

    def record(module, query, key, _values, _dense, _scaling):
        result[module.layer_idx] = assess_routes(query, key, kv_group=module.num_key_value_groups)

    observe_dense(model, tokens, record, tag=PROTOCOL)
    assert len(result) == model.config.num_hidden_layers
    return [result[layer] for layer in sorted(result)]


def aggregate(books):
    rows = [layer for book in books for layer in book["layers"]]
    return {field: np.sum([r[field] for r in rows], axis=0).tolist() for field in rows[0]}


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    model, tokenizer = load_model(args.model)
    books = []
    for record, tokens in dataset(tokenizer, args.sources, args.books, limit=args.limit):
        books.append({**record, "layers": audit(model, tokens)})
        print("verified shortlist reuse book", record["id"], flush=True)
    write_json(args.output, {"protocol": PROTOCOL, "model_sha256": WEIGHTS, "revision": REVISION,
                            "source_list_sha256": sha(args.sources.read_bytes()), "context": CONTEXT,
                            "books": books, "totals": aggregate(books)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "sources", "books", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--limit", type=int, default=BOOKS, choices=(1, BOOKS))
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
