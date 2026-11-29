#!/usr/bin/env python3
"""Measure route relevance under independently switched late question and endpoint cues."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from eval_kam_route_content_crossover import CrossoverAttention
from kam_adapter_preservation import digest
from kam_direct_route_supervision import LAYERS, RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_route_query_specificity import PROTOCOL, VIEWS, WIDTH


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    name, keys, checkpoint, model, stack, projection, attention = load_updated(
        root, source, work, index, CrossoverAttention, position_train=True)
    folder = work / "mu-route-query-specificity"
    manifest, inputs = folder / "manifest.json", folder / "inputs.json"
    spec, prompts = map(read, (manifest, inputs))
    assert spec["protocol"] == PROTOCOL and spec["inputs_sha256"] == digest(inputs)
    assert spec["source_sha256"] == digest(work / "musique-route-transfer" / "manifest.json")
    assert spec["carrier_manifest_sha256"] == digest(work / "transfer-manifest.json")
    output = {}
    attention.mode = "protected"
    with attention.installed():
        for orientation, query, terminal in VIEWS:
            name_view = f"{orientation}{query}{terminal}"
            rows = prompts[name_view]
            statuses, margins = [], []
            assert len(rows) == 2*len(spec["pairs"])
            for i, pair in enumerate(spec["pairs"]):
                view = rows[2*i:2*i+2]
                assert [(r["id"], r["family"], r["expected"]) for r in view] == [
                    (pair["id"], pair["families"][query], j) for j in (0, 1)]
                targets = pair["block_targets"][orientation]
                attention.targets = [torch.tensor(t, device="cuda") for t in targets]
                attention.hits = {}
                seen = retrieval_score(model, stack, projection, {"retrieval": view}, context=WIDTH)
                if query == terminal:
                    margins.extend(seen)
                assert set(attention.hits) == set(LAYERS)
                statuses.append({"id": pair["id"], "layer_hits": attention.hits})
            output[name_view] = {"coverage": statuses, "retrieval": margins}
    write_json(work / f"route-query-specificity-{name}.json", keys | {"protocol": PROTOCOL,
        "adapter_sha256": checkpoint, "fixture_sha256": digest(manifest), "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    args = parser.parse_args()
    evaluate(args.root, args.source, args.work, args.index)
