#!/usr/bin/env python3
"""Evaluate four causal readers on identical ragged QASPER batches on HiPerGator."""

import argparse
from dataclasses import dataclass
from itertools import accumulate
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
import transformers
import triton

from audit_kam_natural_data import digest, stable
from eval_kam_backbone_shortlist import BackboneAttention
from kam_answer_abstention_fit import RUNS, load_trained
from kam_backbone_block_attention import QUERY_TILE, _read_prefill, block_attention, block_routes
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_open_answer import (BATCH, BATCHES_PER_SHARD, BUCKET, DECODE_CAP, PROTOCOL, READERS,
                                          SEEDS, measure, publisher_grader)


TAIL_LENGTHS = {"tail-32": 32, "tail-256": 256}


def width_at(length):
    return BUCKET * ((length + BUCKET - 1) // BUCKET)


def packing(width, starts, stops):
    lengths = [stop - start for start, stop in zip(starts, stops, strict=True)]
    indices = [i * width + t for i, (a, b) in enumerate(zip(starts, stops, strict=True)) for t in range(a, b)]
    return (torch.tensor(indices, device="cuda", dtype=torch.long),
            torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32), max(lengths))


@dataclass
class BatchAttention:
    ends: tuple
    physical_width: int
    keys: tuple
    queries: dict
    bounds: dict

    @classmethod
    def build(cls, ends, width):
        assert max(ends) <= width and min(ends) > 256
        keys = packing(width, [0] * len(ends), ends)
        queries = {name: packing(width, [stop - count for stop in ends], ends)
                   for name, count in TAIL_LENGTHS.items()}
        bounds = {name: torch.tensor([(stop - TAIL_LENGTHS.get(name, 0), stop) for stop in ends],
                                     device="cuda", dtype=torch.int32)
                  for name in ("protected", *TAIL_LENGTHS)}
        return cls(tuple(ends), width, keys, queries, bounds)


def packed(value, indices):
    # Llama projections are stored in token-major order, including after RoPE.
    return value.transpose(1, 2).flatten(0, 1).index_select(0, indices)


class RaggedAttention(BackboneAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if mask is not None or dropout or not module.is_causal or q.size(-2) != k.size(-2):
            raise ValueError("Native QASPER expects causal uncached reads with explicit row boundaries")
        return self.read(q, k, v, scaling), None

    def read(self, q, k, v, scale=None):
        batch, heads, width, dim = q.shape
        plan = self.plan
        assert (batch, width) == (len(plan.ends), plan.physical_width)
        if self.mode == "flash":
            out = torch.zeros((batch, width, heads, dim), device=q.device, dtype=q.dtype)
        else:
            routes = block_routes(q, k, keep_first=True)
            out = _read_prefill(q, k, v, routes, scale, None, None, 1, row_bounds=plan.bounds[self.mode])
            if self.mode == "protected":
                return out
        ki, kc, km = plan.keys
        qi, qc, qm = plan.keys if self.mode == "flash" else plan.queries[self.mode]
        result = torch.ops.aten._flash_attention_forward.default(
            packed(q, qi), packed(k, ki), packed(v, ki), qc, kc, qm, km, 0., True, False, scale=scale)[0]
        out.flatten(0, 1).index_copy_(0, qi, result)
        return out


def kernel_audit(attention):
    torch.manual_seed(731263)
    results = {}
    for width, ends in ((512, (289, 321, 420, 480)), (8192, (4006, 6304, 7539, 8101))):
        attention.plan = BatchAttention.build(ends, width)
        q, k, v = (torch.randn((BATCH, width, h, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                   for h in (32, 8, 8))
        expected = block_attention(q, k, v, keep_first=True)
        stats = {}
        for policy in READERS:
            attention.mode = policy
            actual = attention.read(q, k, v)
            full_match, max_dense_error = 0, 0.
            for i, stop in enumerate(ends):
                start = 0 if policy == "flash" else stop - TAIL_LENGTHS.get(policy, 0)
                assert torch.equal(actual[i, :start], expected[i, :start]), (width, policy, i)
                full_match += actual[i, :start].numel()
                if start < stop:
                    reference = F.scaled_dot_product_attention(
                        q[i:i+1, :, start:stop], k[i:i+1, :, :stop], v[i:i+1, :, :stop],
                        attn_mask=causal_lower_right(stop-start, stop), enable_gqa=True).transpose(1, 2)[0]
                    torch.testing.assert_close(actual[i, start:stop], reference, atol=.012, rtol=.04)
                    max_dense_error = max(max_dense_error, float((actual[i, start:stop] - reference).abs().max()))
                assert torch.isfinite(actual[i, :stop]).all()
                assert not actual[i, ((stop+QUERY_TILE-1)//QUERY_TILE)*QUERY_TILE:].count_nonzero()
            stats[policy] = {"exact_sparse_values": full_match, "max_dense_absolute_error": max_dense_error}
        results[str(width)] = stats
    return results


def batch_tokens(attention, rows):
    lengths = tuple(len(row["ids"]) for row in rows)
    assert len(lengths) == BATCH and all(n + DECODE_CAP <= 8192 for n in lengths)
    ends = tuple(n + DECODE_CAP for n in lengths)
    width = width_at(max(ends))
    data = torch.tensor([r["ids"] + [0] * (width - n) for r, n in zip(rows, lengths, strict=True)],
                        device="cuda", dtype=torch.long)
    attention.plan = BatchAttention.build(ends, width)
    indices = torch.arange(BATCH, device="cuda")
    cursor = torch.tensor(lengths, device="cuda", dtype=torch.long)
    return data, indices, cursor, lengths


def project(model, data, indices, positions):
    with mixed_precision():
        hidden = model.model(input_ids=data, use_cache=False).last_hidden_state
        return model.lm_head(hidden[indices, positions].unsqueeze(1))[:, 0].float()


def causal_audit(model, data, indices, cursor, lengths):
    original = project(model, data, indices, cursor-1)
    altered = data.clone()
    for i, prompt_length in enumerate(lengths):
        altered[i, prompt_length:] = torch.arange(37, 37+altered.size(1)-prompt_length, device="cuda")
    replay = project(model, altered, indices, cursor-1)
    assert torch.isfinite(original).all()
    assert torch.equal(original, replay), (int((original != replay).sum()), float((original-replay).abs().max()))
    return original.numel()


def generate(model, data, indices, cursor, eos_tokens, *, first_observer=None, first_decision=None):
    work = data.clone()
    output = torch.zeros((BATCH, DECODE_CAP), device="cuda", dtype=torch.long)
    counts = torch.zeros(BATCH, device="cuda", dtype=torch.long)
    done = torch.zeros(BATCH, device="cuda", dtype=torch.bool)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step in range(DECODE_CAP):
        positions = cursor + step - 1
        if step == 0 and first_decision is not None:
            logits, force = first_decision(model, work, indices, positions)
            done |= force
        else:
            logits = project(model, work, indices, positions)
        if step == 0 and first_observer is not None:
            first_observer(logits)
        choice = logits.argmax(-1)
        active = ~done
        hit = (choice[:, None] == eos_tokens).any(dim=1) & active
        counts += active & ~hit
        out = torch.where(active & ~hit, choice, 0)
        output[:, step] = out
        work[indices, cursor+step] = out
        done |= hit
        finished = bool(done.all())
        if step == 0:
            first_seconds = perf_counter() - start
            first_peak = torch.cuda.max_memory_allocated() - base
        if finished:
            break
    elapsed = perf_counter() - start
    telemetry = {"first_seconds": first_seconds, "generation_seconds": elapsed, "decode_steps": step+1,
                 "first_peak_bytes": first_peak, "generation_peak_bytes": torch.cuda.max_memory_allocated() - base}
    return output.tolist(), counts.tolist(), done.tolist(), telemetry


@torch.inference_mode()
def run(root, source, checkpoints, work, seed, shard, split):
    assert torch.cuda.get_device_name() == GPU
    manifest = work / "manifest.json"
    spec = json.loads(manifest.read_bytes())
    assert spec["protocol"] == PROTOCOL and tuple(spec["readers"]) == READERS and tuple(spec["seeds"]) == SEEDS
    assert (spec["batch"], spec["bucket"], spec["decode_cap"]) == (BATCH, BUCKET, DECODE_CAP)
    if split == "test":
        pilot = json.loads((work / f"dev-{SEEDS[0]}.json").read_bytes())
        assert pilot["manifest_sha256"] == digest(manifest) and pilot["runtime_sha256"] == runtime_sha256()
        assert len(pilot["kernel_audit"]) == 2 and len(pilot["batches"]) == 2
    panel = work / f"{split}.json"
    evaluation = work / "qasper-test-and-evaluator-v0.3.tgz"
    assert spec["files_sha256"][split] == digest(panel)
    assert spec["publisher_split_archive_sha256"] == digest(evaluation)
    grader, grader_hash = publisher_grader(evaluation)
    assert spec["grader_sha256"] == grader_hash
    rows = json.loads(panel.read_bytes())
    assert [(row["question_id"], len(row["ids"])) for row in rows] == [
        (row["question_id"], row["input_tokens"]) for row in spec["cases"][split]]
    first = shard * BATCH * BATCHES_PER_SHARD
    selection = rows[first:first+BATCH*BATCHES_PER_SHARD] if split == "test" else rows
    assert selection and len(selection) % BATCH == 0
    index = RUNS.index((seed, "answer_and_abstention"))
    _, model, stack, _, receipt = load_trained(root, source, checkpoints, index)
    attention = RaggedAttention(model)
    tokenizer, _ = load_locked_tokenizer(root)
    eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
    assert tokenizer.convert_tokens_to_ids("<|eot_id|>") in eos
    stack.context(None, False)
    batches, records = [], []
    warmed = set()
    with attention.installed():
        audit = kernel_audit(attention) if split == "dev" else None
        for at in range(0, len(selection), BATCH):
            current = selection[at:at+BATCH]
            data, indices, cursor, prompt_lengths = batch_tokens(attention, current)
            buffer_width = data.size(1)
            for length in prompt_lengths:
                for count in TAIL_LENGTHS.values():
                    assert length + DECODE_CAP-count <= length-1 <= length+DECODE_CAP-2 < length+DECODE_CAP
            order = (first//BATCH + at//BATCH + SEEDS.index(seed)) % len(READERS)
            modes = READERS[order:] + READERS[:order]
            batch = {"question_ids": [row["question_id"] for row in current], "prompt_tokens": prompt_lengths,
                     "buffer_width": buffer_width, "modes": modes, "telemetry": {}}
            for mode in modes:
                attention.mode = mode
                if (buffer_width, mode) not in warmed:
                    checked = project(model, data, indices, cursor-1)
                    assert torch.isfinite(checked).all()
                    del checked
                    warmed.add((buffer_width, mode))
                if split == "dev":
                    batch.setdefault("causal_checks", {})[mode] = causal_audit(model, data, indices, cursor, prompt_lengths)
                output, counts, done, telemetry = generate(model, data, indices, cursor, eos)
                batch["telemetry"][mode] = telemetry
                for row, ids, count, stopped in zip(current, output, counts, done, strict=True):
                    text = tokenizer.decode(ids[:count], skip_special_tokens=True)
                    records.append({"question_id": row["question_id"], "policy": mode, "tokens": count,
                                    "cap": not stopped, **measure(grader, text, row["gold"])})
            batches.append(batch)
    payload = {"protocol": PROTOCOL, "seed": seed, "shard": shard, "split": split, "gpu": GPU,
               "torch": str(torch.__version__), "triton": triton.__version__, "transformers": transformers.__version__,
               "manifest_sha256": digest(manifest), "runtime_sha256": runtime_sha256(),
               "fit_receipt_sha256": receipt["fit_receipt_sha256"], "adapter_sha256": receipt["adapter_sha256"],
               "kernel_audit": audit, "batches": batches, "records": records}
    filename = f"{split}-{seed}-{shard:02d}.json" if split == "test" else f"dev-{seed}.json"
    write_json(work / filename, payload)


def runtime_sha256():
    root = Path(__file__).parent
    files = [Path(__file__), root / "kam_backbone_block_attention.py", root / "prepare_kam_qasper_open_answer.py"]
    return stable("".join(digest(path) for path in files))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "checkpoints", "work"):
        cli.add_argument(name, type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("split", choices=("dev", "test"))
    cli.add_argument("shard", type=int, nargs="?", default=0)
    a = cli.parse_args()
    run(a.root, a.source, a.checkpoints, a.work, a.seed, a.shard, a.split)
