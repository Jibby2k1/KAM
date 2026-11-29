#!/usr/bin/env python3
"""Record whether protected shortlist hits follow the bridge across fixed sites."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_backbone_block_attention import block_attention
from kam_direct_route_supervision import LAYERS, OBJECTIVES, RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read
from prepare_kam_route_content_crossover import PLACEMENTS, PROTOCOL, WIDTH


class CrossoverAttention(WindowAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if module.layer_idx not in LAYERS:
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        assert self.mode == "protected" and mask is None and not dropout and module.is_causal
        assert q.size(-2) == k.size(-2) == WIDTH
        result, route = block_attention(q, k, v, scaling, keep_first=True, record_routes=True)
        final = route[..., -1, :]
        a, b = [(final[..., None] == t).any(dim=(-1, -2)) for t in self.targets]
        assert a.shape == b.shape
        self.hits[module.layer_idx] = {"site_a": int(a.sum()), "site_b": int(b.sum()),
                                       "both": int((a & b).sum()), "heads": a.numel()}
        return result, None


@torch.inference_mode()
def evaluate(root, source, work, index, *, fixed=False):
    assert torch.cuda.get_device_name() == GPU and (not fixed or RUNS[index][1] == OBJECTIVES[1])
    name, keys, checkpoint, model, stack, projection, attention = load_updated(
        root, source, work, index, CrossoverAttention, position_train=not fixed)
    style = "fixed" if fixed else "varied"
    folder = work / "mu-route-content-crossover"
    manifest, inputs = folder / "manifest.json", folder / "inputs.json"
    spec, prompts = map(read, (manifest, inputs))
    assert spec["protocol"] == PROTOCOL and spec["inputs_sha256"] == digest(inputs)
    assert spec["source_sha256"] == digest(work / "musique-route-transfer" / "manifest.json")
    output = {}
    attention.mode = "protected"
    with attention.installed():
        for placement in PLACEMENTS:
            rows = prompts[placement]
            statuses, margins = [], []
            for i, case in enumerate(spec["questions"]):
                view = rows[2*i:2*i+2]
                assert [(r["id"], r["family"], r["expected"]) for r in view] == [
                    (case["id"], case["family"], j) for j in (0, 1)]
                attention.targets = [torch.tensor(t, device="cuda") for t in case["block_targets"]]
                attention.hits = {}
                margins.extend(retrieval_score(model, stack, projection, {"retrieval": view}, context=WIDTH))
                assert set(attention.hits) == set(LAYERS)
                statuses.append({"id": case["id"], "layer_hits": attention.hits})
            output[placement] = {"coverage": statuses, "retrieval": margins}
    write_json(work / f"route-content-{style}-{name}.json", keys | {"protocol": PROTOCOL, "fit_type": style,
        "adapter_sha256": checkpoint, "fixture_sha256": digest(manifest), "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    evaluate(args.root, args.source, args.work, args.index, fixed=args.fixed)
