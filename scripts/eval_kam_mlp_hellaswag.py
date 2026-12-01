#!/usr/bin/env python3
"""Run the matched local SiLU adapter on the frozen HellaSwag continuations."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from benchmark_kam_adapter_portable_latency import artifact
from eval_kam_hellaswag import BATCH_TOKENS, COUNT, DEVICE, RUNS, VOCAB_CHUNK, batches, interval
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-ld13-mlp-hellaswag-v1"


def freeze(work, original, owner, baselines):
    manifest, inputs = (baselines / f"hellaswag-{label}.json" for label in ("manifest", "inputs"))
    spec = read(manifest)
    assert spec["inputs_sha256"] == digest(inputs) and len(spec["cases"]) == COUNT
    results = {}
    for index, (seed, _, arm) in enumerate(RUNS):
        file = baselines / f"hellaswag-reader-{index}.json"
        r = read(file)["identity"]
        assert (r["seed"], r["arm"], r["manifest_sha256"], r["gpu"]) == (seed, arm, digest(manifest), DEVICE)
        results[file.stem] = digest(file)
    fits = {}
    for seed in SEEDS:
        a, b = artifact(original, owner, "mlp", seed)
        fits[str(seed)] = {"weights": digest(a), "receipt": digest(b)}
    write_json(work / "mlp-hellaswag-manifest.json", {"protocol": PROTOCOL,
               "source_sha256": digest(Path(__file__)), "original_manifest_sha256": digest(manifest),
               "original_input_sha256": digest(inputs), "baseline_receipts": results, "fit_pins": fits,
               "model": spec["model"], "device": DEVICE, "primary_noninferiority_points": -2.})


def run(work, root, owner, baselines, seed):
    import torch
    from torch.nn.functional import cross_entropy
    from audit_kam_llama_local_mixers import ResearchStack
    from eval_kam_pretrained import pad
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name() == DEVICE
    mark = work / "mlp-hellaswag-manifest.json"
    lock = read(mark)
    assert lock["source_sha256"] == digest(Path(__file__)) and lock["protocol"] == PROTOCOL
    manifest, inputs = (baselines / f"hellaswag-{label}.json" for label in ("manifest", "inputs"))
    assert digest(manifest) == lock["original_manifest_sha256"] and digest(inputs) == lock["original_input_sha256"]
    assert lock["model"] == list(model_identity(root)[:2])
    spec = read(manifest)
    assert digest(root/"model"/"tokenizer.json") == spec["tokenizer_sha256"]
    a, b = artifact(root, owner, "mlp", seed)
    assert {"weights": digest(a), "receipt": digest(b)} == lock["fit_pins"][str(seed)]
    model, codec = load_registered_model(root)
    stack = ResearchStack(model, "mlp", seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(a, map_location="cpu", weights_only=True)["adapter"])
    stack.modules.eval()
    queue = []
    for i, (material, case) in enumerate(zip(read(inputs), spec["cases"], strict=True)):
        assert material["id"] == case["id"] and keyed(material) == case["digest"]
        queue.extend((i, j, len(tail), material["prefix"] + tail) for j, tail in enumerate(material["tails"]))
    assert len(queue) == 4 * COUNT
    records = np.full((COUNT, 4), np.nan)
    wide_seconds, scored_tokens = 0., 0
    with torch.inference_mode(), mixed_precision():
        for index, batch in enumerate(batches(queue)):
            ids, mask = pad([r[-1][:-1] for r in batch], codec.pad_token_id)
            assert ids.numel() <= BATCH_TOKENS
            positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
            stack.context(mask, False)
            torch.cuda.synchronize()
            start = perf_counter()
            hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
            lengths = [row[2] for row in batch]
            features = torch.cat([hidden[i, -length:] for i, length in enumerate(lengths)])
            targets = torch.tensor([t for row in batch for t in row[-1][-row[2]:]], device="cuda")
            losses = []
            for h, y in zip(features.split(VOCAB_CHUNK), targets.split(VOCAB_CHUNK), strict=True):
                scores = model.lm_head(h).float()
                nll = cross_entropy(scores, y, reduction="none")
                if index == 0:
                    audit = scores.logsumexp(dim=-1) - scores.gather(1, y[:, None])[:, 0]
                    assert float((audit - nll).abs().max()) <= .00002
                losses.append(nll)
            values = torch.stack([v.double().sum() for v in torch.cat(losses).split(lengths)]).tolist()
            if index:
                wide_seconds += perf_counter() - start
                scored_tokens += ids.numel()
            for (i, j, _, _), val in zip(batch, values, strict=True):
                records[i, j] = -val
    assert np.isfinite(records).all()
    stack.close()
    write_json(work / f"mlp-hellaswag-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": digest(mark),
               "adapter_sha256": digest(a), "gpu": DEVICE, "torch": str(torch.__version__), "seed": seed,
               "ids": [r["id"] for r in spec["cases"]], "loglikelihood": records.tolist(),
               "timing": {"seconds": wide_seconds, "padded_tokens": scored_tokens}})


def summary(work, baselines, output):
    mark = work / "mlp-hellaswag-manifest.json"
    lock = read(mark)
    parent = baselines / "hellaswag-manifest.json"
    assert digest(parent) == lock["original_manifest_sha256"] and lock["protocol"] == PROTOCOL
    assert lock["source_sha256"] == digest(Path(__file__))
    cases = read(parent)["cases"]
    ids = [r["id"] for r in cases]
    gold = np.asarray([r["gold"] for r in cases])
    groups = [r["source_sha256"] for r in cases]
    chars = np.asarray([r["ending_characters"] for r in cases])
    tokens = np.asarray([r["ending_tokens"] for r in cases])
    signed = {mark.stem: digest(mark), parent.stem: digest(parent)}
    scores = {a: [] for a in ("pretrained", "kam", "dot", "mlp")}
    timings = []
    for i, (_, _, arm) in enumerate(RUNS):
        p = baselines / f"hellaswag-reader-{i}.json"
        assert digest(p) == lock["baseline_receipts"][p.stem]
        r = read(p)
        assert r["ids"] == ids
        scores[arm].append(np.asarray(r["loglikelihood"]))
        signed[p.stem] = digest(p)
    for seed in SEEDS:
        p = work / f"mlp-hellaswag-{seed}.json"
        r = read(p)
        assert r["seed"] == seed and r["gpu"] == DEVICE and r["manifest_sha256"] == digest(mark)
        assert r["adapter_sha256"] == lock["fit_pins"][str(seed)]["weights"] and r["ids"] == ids
        scores["mlp"].append(np.asarray(r["loglikelihood"]))
        signed[p.stem] = digest(p)
        timings.append(r["timing"])
    results = {}
    for i, (method, denom) in enumerate((("character-normalized", chars), ("sum", 1), ("token-normalized", tokens))):
        correct = {a: (np.stack(v) / denom).argmax(axis=-1) == gold for a, v in scores.items()}
        results[method] = {"arms": {a: {"mean": float(r.mean()), "by_seed": r.mean(axis=1).tolist()} for a, r in correct.items()},
                           "mlp_minus_dot": interval(correct["mlp"].astype(float) - correct["dot"], groups, 579309 + i),
                           "mlp_minus_kam": interval(correct["mlp"].astype(float) - correct["kam"], groups, 579318 + i)}
    t = results["character-normalized"]["mlp_minus_dot"]
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signed, "rows": len(cases), "results": results,
                        "primary_noninferiority_gate": t["ci95"][0] >= lock["primary_noninferiority_points"] / 100,
                        "timings": timings})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--owner", type=Path)
    p.add_argument("--baselines", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.original, a.owner, a.baselines)
    elif a.phase == "run":
        run(a.work, a.original, a.owner, a.baselines, a.seed)
    else:
        summary(a.work, a.baselines, a.output)
