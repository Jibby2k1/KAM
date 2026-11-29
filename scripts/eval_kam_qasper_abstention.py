#!/usr/bin/env python3
"""Run the frozen QASPER readers and record the first-token rejection margin."""

import argparse
import math
from pathlib import Path

import torch
import transformers
import triton

from audit_kam_natural_data import digest, stable
from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, causal_audit, generate, project
from eval_kam_qasper_open_answer import runtime_sha256 as open_runtime_sha256
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_abstention import BATCH, BUCKET, DECODE_CAP, PAPERS_PER_SHARD, PROTOCOL, READERS, SEEDS, WINDOW, read
from prepare_kam_qasper_open_answer import measure, publisher_grader


def canonical_margin(logits, first_token):
    scores, tokens = logits.topk(2, dim=-1)
    alternative = torch.where(tokens[:, 0] == first_token, scores[:, 1], scores[:, 0])
    return logits[:, first_token] - alternative


def runtime_sha256():
    here = Path(__file__)
    return stable(open_runtime_sha256() + digest(here) + digest(here.with_name("prepare_kam_qasper_abstention.py")))


@torch.inference_mode()
def run(root, source, checkpoints, work, seed, split, shard):
    assert torch.cuda.get_device_name() == GPU
    manifest = work / "manifest.json"
    spec = read(manifest)
    assert (spec["protocol"], tuple(spec["readers"]), tuple(spec["seeds"])) == (PROTOCOL, READERS, SEEDS)
    assert (spec["batch"], spec["bucket"], spec["decode_cap"], spec["papers_per_shard"]) == (
        BATCH, BUCKET, DECODE_CAP, PAPERS_PER_SHARD)
    fit_lock = work / "choice.json"
    if split == "test":
        choice = read(fit_lock)
        assert choice["protocol"] == PROTOCOL and choice["fit_panel"] == "dev"
        assert (choice["manifest_sha256"], choice["runtime_sha256"]) == (digest(manifest), runtime_sha256())
        assert len({k: v for k, v in choice["raw_sha256"].items() if k.startswith("dev-")}) == sum(
            len(spec["cases"]["dev"]) // PAPERS_PER_SHARD for _ in SEEDS)
    else:
        assert split == "dev"
        choice = None
    evaluation = work / "qasper-test-and-evaluator-v0.3.tgz"
    assert digest(evaluation) == spec["source_inputs"]["test_sha256"]
    grader, grader_hash = publisher_grader(evaluation)
    assert grader_hash == spec["grader_sha256"]
    input_path = work / f"{split}.json"
    assert digest(input_path) == spec["files_sha256"][split]
    rows = read(input_path)
    assert [(r["question_id"], len(r["ids"])) for r in rows] == [(r["question_id"], r["input_tokens"])
                                                               for r in spec["cases"][split]]
    first = shard * PAPERS_PER_SHARD
    cells = rows[first:first+PAPERS_PER_SHARD]
    assert len(cells) == PAPERS_PER_SHARD
    index = RUNS.index((seed, "answer_and_abstention"))
    _, model, stack, _, receipt = load_trained(root, source, checkpoints, index)
    attention = RaggedAttention(model)
    tokenizer, lock = load_locked_tokenizer(root)
    assert digest(lock) == spec["source_inputs"]["tokenizer_sha256"]
    assert tokenizer.encode("INSUFFICIENT", add_special_tokens=False) == spec["abstention_ids"]
    first_token = spec["abstention_ids"][0]
    eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
    assert tokenizer.convert_tokens_to_ids("<|eot_id|>") in eos
    stack.context(None, False)
    records, batches = [], []
    checked = set()
    modes = (WINDOW,) if split == "dev" else READERS
    with attention.installed():
        for at in range(0, len(cells), BATCH):
            current = cells[at:at+BATCH]
            data, indices, cursor, lengths = batch_tokens(attention, current)
            rotate = (first//BATCH + at//BATCH + SEEDS.index(seed)) % len(modes)
            order = modes[rotate:] + modes[:rotate]
            batch = {"question_ids": [row["question_id"] for row in current], "prompt_tokens": lengths,
                     "buffer_width": data.size(1), "policy_order": order, "causal_checks": {}}
            for policy in order:
                attention.mode = policy
                shape = batch["buffer_width"], policy
                if shape not in checked:
                    if at == 0:
                        batch["causal_checks"][policy] = causal_audit(model, data, indices, cursor, lengths)
                    else:
                        assert torch.isfinite(project(model, data, indices, cursor-1)).all()
                    checked.add(shape)
                observed = []

                def capture(logits):
                    observed.append(canonical_margin(logits, first_token))

                output, counts, stopped, _ = generate(model, data, indices, cursor, eos,
                                                       first_observer=capture if policy == WINDOW else None)
                margin = observed[0].tolist() if policy == WINDOW else [None] * BATCH
                for row, ids, count, finished, score in zip(current, output, counts, stopped, margin, strict=True):
                    text = tokenizer.decode(ids[:count], skip_special_tokens=True)
                    values = measure(grader, text, row["gold"])
                    assert score is None or math.isfinite(score)
                    record = {"question_id": row["question_id"], "policy": policy, **values,
                              "tokens": count, "cap": not finished, "margin": score}
                    if choice is not None and policy == WINDOW:
                        threshold = choice["threshold"]
                        record["emit_canonical"] = threshold is not None and score >= threshold
                    records.append(record)
            batches.append(batch)
    write_json(work / f"{split}-{seed}-{shard:02d}.json", {
        "protocol": PROTOCOL, "split": split, "seed": seed, "shard": shard, "gpu": GPU,
        "torch": str(torch.__version__), "transformers": transformers.__version__, "triton": triton.__version__,
        "manifest_sha256": digest(manifest), "runtime_sha256": runtime_sha256(),
        "adapter_sha256": receipt["adapter_sha256"], "fit_receipt_sha256": receipt["fit_receipt_sha256"],
        "choice_sha256": digest(fit_lock) if choice is not None else None, "records": records, "batches": batches})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "checkpoints", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("shard", type=int)
    a = parser.parse_args()
    run(a.root, a.source, a.checkpoints, a.work, a.seed, a.split, a.shard)
