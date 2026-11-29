#!/usr/bin/env python3
"""Measure first-response evidence mass under the exact 1K and padded 8K inputs."""
import argparse
import math
from pathlib import Path

import torch

from audit_kam_native_displayed_witnesses import TRACE_PROTOCOL
from eval_kam_candidate_free_deletion import BATCH, project
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_backbone_block_attention import BLOCK, QUERY_TILE, block_attention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import MASS_GROUPS as GROUPS, MASS_LAYERS as LAYERS, MASS_MEASURES as MEASURES
from kam_native_attention_protocols import MASS_PROTOCOL as PROTOCOL, MASS_READERS as POLICIES
from kam_query_window_flash import WindowAttention
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_evidence_loss import read

OBJECTIVE = "answer_and_abstention"
INPUTS = ((1024, "compact-retrieve-read", "compact"), (8192, "compact-width-padding", "padded"))


class PrefixMassAttention(WindowAttention):
    trace = False

    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if not self.trace:
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        assert mask is None and not dropout and module.is_causal and q.size(-2) == k.size(-2)
        assert self.mode in POLICIES
        routes = None
        if self.mode == "protected":
            output, routes = block_attention(q, k, v, scaling, keep_first=True, record_routes=True)
            answer = output, None
        else:
            answer = super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        self.measured[module.layer_idx] = self.measure(q, k, routes, scaling)
        return answer

    @torch.autocast(device_type="cuda", enabled=False)
    def measure(self, q, k, routes, scaling):
        position = self.position
        batch, heads, _, dim = q.shape
        kv_groups = k.size(1)
        lookup = k[:, :, :position + 1].float().transpose(-1, -2)
        query = q[:, :, position].float().reshape(batch, kv_groups, heads // kv_groups, dim)
        logits = (query @ lookup).reshape(batch, heads, position + 1)
        assert logits.dtype == torch.float32
        weights = (logits * (scaling if scaling is not None else 1 / math.sqrt(dim))).softmax(-1)
        dense = weights @ self.group_masks
        if routes is None:
            kept = dense
        else:
            chosen = routes[:, :, position // QUERY_TILE]
            valid = (chosen >= 0) & (chosen <= position // BLOCK)
            mask_kept = ((chosen[..., None] == self.blocks) & valid[..., None]).any(-2)
            assert mask_kept[:, :, position].all()
            kept = (weights * mask_kept) @ self.group_masks
        assert dense.dtype == kept.dtype == torch.float32
        return torch.stack((dense, kept), -1)


def masks_for_cases(cases, position, extension, prefix):
    masks = torch.zeros((len(cases), position + 1, len(GROUPS)), device="cuda", dtype=torch.float32)
    for j, case in enumerate(cases):
        start, stop = [v + extension for v in case["candidate_span"]]
        assert prefix + extension <= start < stop <= position + 1
        masks[j, start:stop, 3] = 1
        masks[j, prefix:prefix + extension, 4] = 1
        for span in case["support_spans"]:
            a, b = span["start"] + extension, span["stop"] + extension
            assert start <= a < b <= stop
            role = 1 if span["role"] == case["depth"] - 1 else 0
            masks[j, a:b, role] = 1
            masks[j, a:b, 2] = 1
    return masks


@torch.inference_mode()
def run(root, source, work, index, policy):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    torch.backends.cuda.matmul.allow_tf32 = False
    name, model, stack, attention, fit = load_trained(root, source, work, index, PrefixMassAttention)
    fixture = work / "compact-prefix-attention-targets.json"
    targets = read(fixture)
    assert targets["protocol"] == TRACE_PROTOCOL and targets["added_reference_tokens"] == 7168
    cases = targets["cases"]
    assert len(cases) == 64 and sum(c["depth"] == 2 for c in cases) == 32
    attention.mode = policy
    widths = {}
    with attention.installed():
        for width, folder, tag in INPUTS:
            directory = work / folder
            manifest = directory / "manifest.json"
            path = directory / "tokens-annotated.json"
            assert digest(manifest) == targets[f"{tag}_manifest_sha256"]
            assert digest(path) == targets[f"{tag}_tokens_sha256"] == read(manifest)["input_sha256"]["annotated"]
            lookup = {item["id"]: item["ids"] for item in read(path) if item["status"] == "present"}
            end = width - DECODE_CAP
            attention.position = end - 1
            attention.blocks = torch.arange(end, device="cuda") // BLOCK
            mask = torch.ones((BATCH, width), device="cuda", dtype=torch.bool)
            positions = torch.arange(width, device="cuda").expand(BATCH, -1).contiguous()
            stack.context(mask, False)
            records = []
            parity = 0
            for start in range(0, len(cases), BATCH):
                cells = cases[start:start+BATCH]
                tokens = torch.zeros((BATCH, width), device="cuda", dtype=torch.long)
                tokens[:, :end] = torch.tensor([lookup[c["id"]] for c in cells], device="cuda")
                attention.group_masks = masks_for_cases(cells, attention.position, width - 1024,
                                                         targets["fixed_prefix_tokens"])
                attention.measured = {}
                if start == 0:
                    attention.trace = False
                    reference = project(model, tokens, mask, positions, attention.position)
                attention.trace = True
                scores = project(model, tokens, mask, positions, attention.position)
                if start == 0:
                    assert torch.equal(scores, reference), (width, policy, int((scores != reference).sum()))
                    parity = scores.numel()
                assert set(attention.measured) == set(range(LAYERS))
                records.append(torch.stack([attention.measured[l] for l in range(LAYERS)], dim=1).cpu())
            values = torch.cat(records)
            assert values.shape == (64, LAYERS, 32, len(GROUPS), len(MEASURES))
            assert torch.isfinite(values).all() and (values[..., 1] <= values[..., 0] + 1e-6).all()
            widths[str(width)] = {"exact_instrumentation_logits": parity, "head_mean": values.mean(0).tolist(),
                                  "case_by_layer": values.mean(2).tolist()}
    write_json(work / f"compact-prefix-mass-{name}-{policy}.json", fit | {
        "protocol": PROTOCOL, "fit_protocol": fit["protocol"], "target_sha256": digest(fixture),
        "reader": policy, "groups": GROUPS, "measures": MEASURES, "widths": widths, "audit_dtype": "float32",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("index", type=int, choices=[i for i,r in enumerate(RUNS) if r[1] == OBJECTIVE])
    parser.add_argument("policy", choices=POLICIES)
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index, args.policy)
