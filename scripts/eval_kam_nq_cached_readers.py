#!/usr/bin/env python3
"""Compare cache serving paths for two readers on frozen Natural Questions pairs."""

import argparse
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read

PROTOCOL = "kam-nq-frozen-cached-readers-v1"
MODES = ("tail-32", "flash")
ARMS = ("uncached", "cached", "retried")
LABELS = ("supported", "unanswerable")
BANDS = ((256, 2048), (2048, 4096), (4096, 8128))
PAIRS_PER_SHARD = 12
TIME_FIELDS = ("first_seconds", "generation_seconds", "peak_bytes")


def freeze(source, output):
    native = read(source)
    assert native["protocol"] == "kam-nq-native-abstention-later-capacity-v1" and native["split"] == "test"
    assert len(native["pairs"]) == 96
    picked = []
    for a, b in BANDS:
        for positive in (False, True):
            eligible = [row for row in native["pairs"]
                        if all(a < row[label]["input_tokens"] <= b for label in LABELS)
                        and row["length_difference"] != 0 and (row["length_difference"] > 0) == positive]
            ordered = sorted(eligible, key=lambda row: stable(PROTOCOL + row["supported"]["id"]))
            assert len(ordered) >= 8
            picked.extend(ordered[:8])
    picked.sort(key=lambda row: (row["supported"]["input_tokens"], row["supported"]["id"]))
    for key in ("id", "title_sha256", "input_sha256"):
        assert len({p[label][key] for p in picked for label in LABELS}) == 96
    assert len(picked) == 48 and len(picked) % PAIRS_PER_SHARD == 0
    write_json(output, {"protocol": PROTOCOL, "source_manifest_sha256": digest(source),
        "source_tokens_sha256": native["raw_sha256"], "seeds": SEEDS, "batch": BATCH, "arms": ARMS,
        "modes": MODES, "pairs_per_shard": PAIRS_PER_SHARD, "cases": picked})


def run(work, native, root, source, checkpoints, seed, shard):
    import torch

    import eval_kam_verified_response_cache
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest = work/"nq-cached-readers-manifest.json"
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL and torch.cuda.get_device_name() == GPU
    assert spec["source_manifest_sha256"] == digest(native/"nq-native-test-manifest.json")
    fixture = native/"nq-native-test.json"
    assert spec["source_tokens_sha256"] == digest(fixture)
    assert 0 <= shard < len(spec["cases"])//PAIRS_PER_SHARD
    first = shard*PAIRS_PER_SHARD
    selected = spec["cases"][first:first+PAIRS_PER_SHARD]
    by_id = {p["supported"]["id"]: p for p in read(fixture)}
    ordered = []
    for pair in selected:
        for label in LABELS:
            fixed, raw = pair[label], by_id[pair["supported"]["id"]][label]
            assert fixed == {k: raw[k] for k in fixed} and keyed(raw["ids"]) == fixed["input_sha256"]
            assert len(raw["ids"]) == fixed["input_tokens"] and bool(raw["answers"]) == (label == "supported")
            ordered.append(raw | {"label": label})
    grader = native/"evaluate-v2.0.py"
    assert GRADER_SHA == digest(grader)
    official = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), grader.name, "exec"), official.__dict__)
    adapter_sha = read(native/"qasper-choice.json")["adapter_sha256"][str(seed)]
    tokenizer, token_file = load_locked_tokenizer(root)
    assert digest(token_file) == read(native/"qasper-sufficiency-manifest.json")["source_inputs"]["tokenizer_sha256"]
    batches, warmed = [], set()
    with torch.inference_mode(), mixed_precision():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints,
                                                  RUNS.index((seed, "answer_and_abstention")))
        assert adapter_sha == receipt["adapter_sha256"]
        stack.context(None, False)
        reference, cache = RaggedAttention(model), StaticRaggedWindowCache(model)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        for at in range(0, len(ordered), BATCH):
            current = ordered[at:at+BATCH]
            data, indices, cursor, lengths = batch_tokens(reference, current)
            number = (first*2+at)//BATCH + SEEDS.index(seed)
            modes = MODES if number % 2 == 0 else MODES[::-1]
            batch = {"ids": [r["id"] for r in current], "width": data.size(1), "lengths": lengths,
                     "reader_order": modes, "readers": {}}
            for index, mode in enumerate(modes):
                reference.mode = cache.mode = mode
                turn = (number+index) % len(ARMS)
                order = ARMS[turn:]+ARMS[:turn]
                data_by_arm = eval_kam_verified_response_cache.benchmark_batch(
                    model, stack, reference, cache, data, indices, cursor, lengths, eos, order, warmed)
                parent = data_by_arm["uncached"]
                block = {"arm_order": order, "arms": {}}
                for arm, result in data_by_arm.items():
                    exact = ((result["ids"] == parent["ids"]).all(dim=-1) &
                             (result["counts"] == parent["counts"])).tolist()
                    records = []
                    for row, ids, n in zip(current, result["ids"].tolist(), result["counts"].tolist(), strict=True):
                        answer = tokenizer.decode(ids[:n], skip_special_tokens=True)
                        records.append({"id": row["id"], "label": row["label"], "output_tokens": n,
                                        **reader_metrics(official, answer, row["answers"])})
                    block["arms"][arm] = {"exact": exact, "records": records,
                        "first_logits_exact": torch.equal(result["first_logits"], parent["first_logits"]),
                        "time": {k: result[k] for k in TIME_FIELDS},
                        **{key: result[key] for key in ("first_mismatch_step", "parts_seconds", "retry") if key in result}}
                batch["readers"][mode] = block
            batches.append(batch)
    write_json(work/f"nq-cached-readers-{seed}-{shard}.json", {"protocol": PROTOCOL, "seed": seed,
        "shard": shard, "gpu": GPU, "manifest_sha256": digest(manifest), "source_sha256": digest(Path(__file__)),
        "shared_source_sha256": digest(Path(eval_kam_verified_response_cache.__file__)),
        "grader_sha256": digest(grader), "adapter_sha256": adapter_sha, "batches": batches})


def summarize(work):
    manifest = work/"nq-cached-readers-manifest.json"
    spec, frozen = read(manifest), read(work/"qasper-choice.json")
    assert spec["protocol"] == PROTOCOL and tuple(spec["arms"]) == ARMS
    n = spec["pairs_per_shard"]
    pairs = spec["cases"]
    n_shards = len(pairs)//n
    hashes, seeds, source_hashes = {}, [], set()
    for seed in SEEDS:
        by_seed = []
        for shard in range(n_shards):
            path = work/f"nq-cached-readers-{seed}-{shard}.json"
            packet = read(path)
            assert (packet["protocol"], packet["seed"], packet["shard"]) == (PROTOCOL, seed, shard)
            assert packet["manifest_sha256"] == digest(manifest) and packet["grader_sha256"] == GRADER_SHA
            assert packet["adapter_sha256"] == frozen["adapter_sha256"][str(seed)]
            source_hashes.add((packet["source_sha256"], packet["shared_source_sha256"]))
            expected = [row[label]["id"] for row in pairs[shard*n:(shard+1)*n] for label in LABELS]
            assert [qid for batch in packet["batches"] for qid in batch["ids"]] == expected
            by_seed.extend(packet["batches"])
            hashes[path.stem] = digest(path)
        seeds.append(by_seed)
    assert len(source_hashes) == 1
    all_batches = [row for seed in seeds for row in seed]
    paired = np.random.default_rng(731837).integers(len(seeds[0]), size=(10000, len(seeds[0])))
    titles = {label: np.array([row[label]["title_sha256"] for row in pairs]) for label in LABELS}
    n_outputs = len(pairs)*len(SEEDS)*2
    cells, quality, times = {}, {}, {}
    for mode, arm in product(MODES, ARMS):
        group = [b["readers"][mode]["arms"][arm] for b in all_batches]
        exact = sum(sum(x["exact"]) for x in group)
        bitwise = all(x["first_logits_exact"] for x in group)
        quality[mode,arm] = {}
        for metric, label in (("f1", LABELS[0]), ("em", LABELS[0]), ("abstained", LABELS[1])):
            quality[mode,arm][metric] = np.array([[r[metric] for b in per_seed
                for r in b["readers"][mode]["arms"][arm]["records"] if r["label"] == label] for per_seed in seeds])
        times[mode,arm] = np.array([[b["readers"][mode]["arms"][arm]["time"]["generation_seconds"]
                                      for b in per_seed] for per_seed in seeds])
        savings = 1-times[mode,arm]/np.array([[b["readers"][mode]["arms"]["uncached"]["time"]["generation_seconds"]
                                             for b in per_seed] for per_seed in seeds])
        cells[mode+"-"+arm] = {"exact_outputs": exact, "first_logits_bitwise": bitwise,
            "rejects": sum(x.get("first_mismatch_step") is not None for x in group),
            "fallbacks": sum(x.get("retry", {}).get("second_mismatch_step") is not None for x in group),
            "time": {k: np.quantile([x["time"][k] for x in group], (.5,.95)).tolist() for k in TIME_FIELDS},
            "paired_median_time_saved_vs_same_uncached": float(np.median(savings)),
            "exact_gate": exact == n_outputs and bitwise,
            "quality": {key: article_ci(values, titles[LABELS[key == "abstained"]])
                        for key, values in quality[mode,arm].items()}}
    head_to_head = {}
    for other in ("cached", "retried"):
        saved = 1-times["tail-32","retried"]/times["flash",other]
        head_to_head[other] = {"hybrid_median_time_saved_vs_full_flash": float(np.median(saved)),
            "paired_bootstrap95_time_saved": np.quantile(np.median(saved[:,paired], axis=(0,2)), (.025,.975)).tolist(),
            "quality_deltas": {key: article_ci(quality["tail-32","retried"][key].astype(float)-
                                             quality["flash",other][key], titles[LABELS[key == "abstained"]])
                               for key in quality["tail-32","retried"]}}
    head = head_to_head["retried"]
    interval = head["quality_deltas"]["f1"]["article_bootstrap95_given_seeds"]
    return {"protocol": PROTOCOL, "manifest_sha256": digest(manifest), "raw_sha256": hashes,
        "source_hashes": sorted(source_hashes), "pairs": len(pairs), "presentations": n_outputs, "cells": cells,
        "batches": len(all_batches), "hybrid_verified_vs_full_flash": head_to_head,
        "verified_hybrid_advantage_gate": cells["tail-32-retried"]["exact_gate"] and cells["flash-retried"]["exact_gate"]
            and head["hybrid_median_time_saved_vs_full_flash"] >= .05
            and head["paired_bootstrap95_time_saved"][0] > 0 and interval[0] >= -.02}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, names in (("freeze", ("source", "output")), ("run", ("work", "native", "root", "source", "checkpoints")),
                          ("summary", ("work", "output"))):
        cmd = sub.add_parser(action)
        for name in names:
            cmd.add_argument(name, type=Path)
        if action == "run":
            cmd.add_argument("--seed", type=int, choices=SEEDS, required=True)
            cmd.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.source, args.output)
    elif args.action == "run":
        run(args.work, args.native, args.root, args.source, args.checkpoints, args.seed, args.shard)
    else:
        write_json(args.output, summarize(args.work))
