#!/usr/bin/env python3
"""Recombine propagated dense and sparse query, key and value states."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.models.llama.modeling_llama import repeat_kv

from audit_kam_omitted_attention import BOOKS, CONTEXT, REVISION, WEIGHTS, dataset, load_model, observe_dense, sha, write_json
from eval_kam_omitted_attention import tile_book

PROTOCOL = "kam-propagated-attention-state-swap-v1"
MODES = tuple("".join(parts) for parts in product("ds", repeat=3))
POSITIONS = torch.arange(CONTEXT - 512, CONTEXT, 32)


def audit(model, tokens):
    before, results = {}, {}
    causal = torch.arange(CONTEXT) <= POSITIONS[:, None]

    def project(module, output):
        return module.o_proj(output.transpose(0, 1).flatten(1))

    def read(query, key, value, scaling):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=causal, scale=scaling)

    def capture(module, query, key, value, dense, scaling):
        group = module.num_key_value_groups
        query = query[:, POSITIONS].clone()
        key_bank, value_bank = [x[::group].clone() for x in (key, value)]
        readout = read(query, key, value, scaling)
        np_ref = dense[POSITIONS].transpose(0, 1)
        absolute = float((readout - np_ref).abs().max())
        assert torch.allclose(readout, np_ref, atol=2e-4, rtol=2e-4), absolute
        before[module.layer_idx] = ((query, key_bank, value_bank), project(module, readout), absolute)

    observe_dense(model, tokens, capture, tag=PROTOCOL + "-dense")

    def protected(module, query, key, value, mask, scaling, **_):
        assert query.size(0) == 1 and mask is None
        group = module.num_key_value_groups
        dense, reference, absolute = before.pop(module.layer_idx)
        runtime = (query[0][:, POSITIONS], key[0], value[0])
        lookup = {"d": dense, "s": runtime}
        squared = {}
        for mode in MODES:
            q = lookup[mode[0]][0]
            k = lookup[mode[1]][1].repeat_interleave(group, dim=0)
            v = lookup[mode[2]][2].repeat_interleave(group, dim=0)
            reading = project(module, read(q, k, v, scaling))
            squared[mode] = float((reading - reference).double().square().sum())
        assert squared["ddd"] < 1e-7
        results[module.layer_idx] = {"dense_energy": float(reference.double().square().sum()),
                                     "projected_error": squared, "manual_dense_max_absolute": absolute}
        key_heads, value_heads = (repeat_kv(x, group)[0] for x in (key, value))
        answer = tile_book(query[0], key_heads, value_heads, scaling, "protected")
        return answer.transpose(0, 1).unsqueeze(0).contiguous(), None

    AttentionInterface.register(PROTOCOL, protected)
    old = model.config._attn_implementation
    model.config._attn_implementation = PROTOCOL
    try:
        model.model(torch.tensor([tokens]), use_cache=False)
    finally:
        model.config._attn_implementation = old
    assert not before and sorted(results) == list(range(model.config.num_hidden_layers))
    return [results[layer] for layer in sorted(results)]


def aggregate(books):
    ranges = {"all": (0, 30), "early": (0, 10), "middle": (10, 20), "late": (20, 30)}
    result = {}
    count = len(books)
    draws = np.random.default_rng(203118).integers(count, size=(20_000, count))
    for label, (start, end) in ranges.items():
        samples = [book["layers"][start:end] for book in books]
        energy = np.array([sum(row["dense_energy"] for row in rows) for rows in samples])
        values = {mode: np.array([sum(row["projected_error"][mode] for row in rows) for rows in samples]) / energy
                  for mode in MODES}
        base = values["sss"]
        main = (values["dss"] - values["sdd"])[draws].mean(axis=1) / base[draws].mean(axis=1)
        result[label] = {"policies": {mode: {"mean_normalized_error": float(errors.mean()),
                                            "fraction_removed_vs_all_sparse_states":
                                                float((base - errors).mean() / base.mean())}
                                      for mode, errors in values.items()},
                         "main_memory_minus_query_fraction_removed":
                             float((values["dss"] - values["sdd"]).mean() / base.mean()),
                         "main_paired_book_bootstrap95": np.quantile(main, (.025, .975)).tolist()}
    return result


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    model, tokenizer = load_model(args.model)
    held = set(json.loads(args.selection.read_text())["test_books"])
    assert len(held) == 8 and model.config.num_hidden_layers == 30
    frame = [(record, tokens) for record, tokens in dataset(tokenizer, args.sources, args.books, limit=BOOKS)
             if record["id"] in held]
    assert len(frame) == len(held)
    books = []
    if args.smoke:
        frame = frame[:1]
    for record, tokens in frame:
        books.append({**record, "layers": audit(model, tokens)})
        print("completed causal state swaps", record["id"], flush=True)
    write_json(args.output, {"protocol": PROTOCOL, "model_sha256": WEIGHTS, "revision": REVISION,
                            "device": "cpu", "torch": torch.__version__, "positions": POSITIONS.tolist(),
                            "selection_sha256": sha(args.selection.read_bytes()),
                            "source_list_sha256": sha(args.sources.read_bytes()), "books": books,
                            "panels": aggregate(books)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "sources", "books", "selection", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
