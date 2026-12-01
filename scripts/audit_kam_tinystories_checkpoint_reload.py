#!/usr/bin/env python3
"""Read-only CPU replay of the Phase 6 TinyStories confirmation endpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kam.transformer.baselines import build_baseline


ARMS = ("T-KAM-F", "T-WIDE")
AGES = (1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000, 30_000_000, 40_000_000, 50_000_000)
WIDTH, VALIDATION_BATCH, WINDOW_SEED = 128, 16, 602214
TRAIN_NBYTES = 128 * 1024 * 1024
TOKENIZER_SHA = hashlib.sha256(b"immutable_byte_256:v1").hexdigest()
CORPUS = {
    "validation": ("TinyStories-valid.validation.txt", 11_251_300,
                   "cd86432a3efbee3d7bc32902641ce3272830f696ddc12e15514d1f7800b23603"),
    "test": ("TinyStories-valid.test.txt", 11_251_301,
             "2ea11a0939f6e0a536e317e91aac293035886d138a0879ea4f38ee3396e32671"),
}


def windows(corpus):
    offset = TRAIN_NBYTES
    panels = {}
    hashes = {}
    for split, (filename, length, checksum) in CORPUS.items():
        data = (corpus / filename).read_bytes()
        assert len(data) == length and hashlib.sha256(data).hexdigest() == checksum, split
        rng = torch.Generator().manual_seed(WINDOW_SEED)
        starts = torch.randint(offset, offset + length - WIDTH - 1, (VALIDATION_BATCH,), generator=rng) - offset
        content = b"".join(data[i:i + WIDTH + 1] for i in starts.tolist())
        hashes[split] = hashlib.sha256(content).hexdigest()
        encoded = torch.frombuffer(bytearray(content), dtype=torch.uint8).long().reshape(-1, WIDTH + 1)
        panels[split] = (encoded[:, :-1].contiguous(), encoded[:, 1:].contiguous())
        offset += length
    return panels, hashes


def restore(row, path, init_seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        model, _ = build_baseline(
            row["architecture"], scale=row["scale"], vocab_size=256, max_seq_len=WIDTH,
            num_supports=row["num_supports"], top_k=row["top_k"], seed=row["training_seed"],
            target_parameters=row["target_parameter_budget"],
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert set(checkpoint) == {"model", "row", "metrics"} and checkpoint["row"] == row
    tokens_per_update = WIDTH * row["batch_size"]
    expected_tokens = math.ceil(row["minimum_tokens"] / tokens_per_update) * tokens_per_update
    assert checkpoint["metrics"]["tokens"] == expected_tokens
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), checkpoint["metrics"]


def archive_row(archive, row):
    data = (archive / "rows" / "confirmation_v2" / f"{row['row_id']}.json").read_bytes()
    receipt = json.loads(data)
    assert receipt["status"] == "pass" and receipt["metrics"]["tokenizer_sha256"] == TOKENIZER_SHA
    assert all(receipt[key] == value for key, value in row.items())
    archived, = receipt["metrics"]["subruns"]
    ages = np.asarray(AGES)
    assert tuple(point["checkpoint_target_tokens"] for point in archived["loss_history"]) == AGES
    actual_ages = np.asarray([point["tokens"] for point in archived["loss_history"]], dtype=np.int64)
    assert np.array_equal(actual_ages, ((ages + WIDTH * VALIDATION_BATCH - 1) // (WIDTH * VALIDATION_BATCH)) * WIDTH * VALIDATION_BATCH)
    for split, (_, _, checksum) in CORPUS.items():
        assert archived[f"{split}_sha256"] == checksum
    return archived, hashlib.sha256(data).hexdigest()


@torch.inference_mode()
def replay(row, archive, panels):
    stub = f"{row['row_id']}_seed{row['seed']}"
    path = archive / "checkpoints" / f"{stub}_final.pt"
    archived, _ = archive_row(archive, row)
    first, metadata = restore(row, path, 191)
    second, repeated = restore(row, path, 380)
    assert metadata == repeated and metadata["validation_loss"] == archived["validation_loss"]
    actual = {}
    for split, (inputs, targets) in panels.items():
        logits = first(inputs)
        assert torch.equal(logits, second(inputs)) and torch.isfinite(logits).all()
        actual[split] = float(F.cross_entropy(logits.flatten(0, 1), targets.flatten()))
    with path.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "arm":row["architecture"], "seed":row["seed"], "row_id":row["row_id"],
        "checkpoint_sha256":checkpoint_sha, "tokens":metadata["tokens"],
        "two_independent_cpu_reloads_bitwise_equal":True,
        "archived_validation_nll_curve":[point["validation_loss"] for point in archived["loss_history"]],
        "original_cuda_bf16_nll":{"validation":archived["validation_loss"], "test":archived["test_loss"]},
        "cpu_fp32_nll":actual,
    }


def summary(archive, rows):
    seeds = sorted({seed for seed, _ in rows})
    vals = []
    receipt_hashes = {}
    for seed in seeds:
        pair = []
        for arm in ARMS:
            row = rows[seed, arm]
            archived, receipt_hashes[row["row_id"]] = archive_row(archive, row)
            pair.append([point["validation_loss"] for point in archived["loss_history"]] + [archived["test_loss"]])
        vals.append(pair)
    vals = np.asarray(vals, dtype=np.float64)
    if vals.shape != (30, 2, 9) or not np.isfinite(vals).all():
        raise ValueError("expected both complete eight-age curves and final test NLL for every pair")
    boot = np.random.default_rng(6606).integers(0, len(seeds), size=(20_000, len(seeds)))
    curves = []
    for i, age in enumerate((*AGES, AGES[-1])):
        mean = vals[..., i].mean(axis=0)
        med = np.median(vals[..., i], axis=0)
        pair = vals[:, 0, i] - vals[:, 1, i]
        gap = float(pair.mean())
        interval = np.quantile(pair[boot].mean(axis=1), [.025, .975]).tolist()
        curves.append({
            "split":"test" if i == len(AGES) else "validation",
            "registered_tokens":age,
            "actual_training_labels":((age + WIDTH * VALIDATION_BATCH - 1) // (WIDTH * VALIDATION_BATCH)) * WIDTH * VALIDATION_BATCH,
            "arms":{arm:{"mean_nll":float(mean[a]), "median_nll":float(med[a]),
                          "geometric_mean_byte_perplexity":math.exp(mean[a]),
                          "bits_per_byte":float(mean[a]/math.log(2))} for a, arm in enumerate(ARMS)},
            "paired_routed_minus_dot_nll":gap, "paired_bootstrap_95_nll":interval,
            "paired_routed_minus_dot_bits_per_byte":gap/math.log(2),
            "paired_bootstrap_95_bits_per_byte":[value/math.log(2) for value in interval],
            "paired_relative_byte_perplexity":math.expm1(gap),
            "paired_bootstrap_95_relative_byte_perplexity":[math.expm1(value) for value in interval],
            "seeds_routed_lower_nll":int((pair < 0).sum()),
        })
    return {"inference":"historical descriptive replay, paired seed bootstrap conditional on fixed windows",
            "archive_rows_sha256":receipt_hashes, "paired_seeds":seeds, "curves":curves}


def run(archive, corpus, seeds, *, summary_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest_source = (archive / "manifest.jsonl").read_bytes()
    manifest = [json.loads(line) for line in manifest_source.splitlines()]
    rows = {(row["seed"], row["architecture"]):row for row in manifest if row["cohort"] == "primary"}
    assert len(rows) == 60 and len(set(seeds)) == len(seeds)
    panels, hashes = windows(corpus)
    for seed in {seed for seed, _ in rows}:
        pair = [rows[seed, arm] for arm in ARMS]
        for field in ("corpus_id", "data_seed", "training_seed", "minimum_tokens", "batch_size", "sequence_length"):
            assert pair[0][field] == pair[1][field], field
    report = (summary(archive, rows) if summary_only else
              {"rows":[replay(rows[seed, arm], archive, panels) for seed in seeds for arm in ARMS]})
    return {
        "protocol":"kam-tinystories-legacy-checkpoint-reload-v1", "torch":torch.__version__,
        "ages":AGES, "validation_and_test_byte_windows_sha256":hashes,
        "archive_manifest_sha256":hashlib.sha256(manifest_source).hexdigest(),
        "context_bytes":WIDTH, "windows_per_panel":VALIDATION_BATCH, "tokens_per_panel":WIDTH * VALIDATION_BATCH,
        "tokenizer_sha256":TOKENIZER_SHA, "heldout_split_sha256":{split:stamp for split, (_, _, stamp) in CORPUS.items()},
        **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(71001, 71002, 71003))
    parser.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
    print(json.dumps(run(options.archive, options.corpus, options.seeds, summary_only=options.summary_only), indent=2, sort_keys=True))
