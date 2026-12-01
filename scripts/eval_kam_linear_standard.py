#!/usr/bin/env python3
"""Evaluate the matched tokenwise linear reader on the original five-task suite."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_linear_full_corpora import linear_files
from eval_kam_local_mixer_transfer import CODE, DEVICE, TASKS, classic_file
from kam_adapter_preservation import LLAMA_ID, LLAMA_REVISION, LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-linear-standard-v1"
MARGIN = -.02


def freeze(work, owner, previous):
    source = previous / "local-mixer-transfer-manifest.json"
    lock = read(source)
    parent = owner / "llama-local-rank-manifest.json"
    fits = {}
    for seed in SEEDS:
        receipt, checkpoint = linear_files(owner, seed)
        row = read(receipt)
        assert row["manifest_sha256"] == digest(parent) and row["checkpoint_sha256"] == digest(checkpoint)
        fits[str(seed)] = {"receipt": digest(receipt), "checkpoint": digest(checkpoint)}
    write_json(work / "linear-standard-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "pinned_parent": digest(source),
        "fit_parent": digest(parent), "fits": fits, "tasks": lock["classic"], "counts": TASKS,
        "sandbox": lock["sandbox_image_sha256"], "noninferiority_margin": MARGIN,
    })


def run(work, owner, root, seed):
    import torch

    from audit_kam_llama_local_rank import RankStack
    from eval_kam_pretrained import load_cases, score_task
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity

    class CacheIndependentLinear(RankStack):
        def context(self, mask, use_cache):
            super().context(mask, False)

    manifest = work / "linear-standard-manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert torch.cuda.get_device_name() == DEVICE
    assert list(model_identity(root)[:2]) == [LLAMA_ID, LLAMA_REVISION]
    assert lock["fit_parent"] == digest(owner / "llama-local-rank-manifest.json")
    receipt, checkpoint = linear_files(owner, seed)
    pin = {"receipt": digest(receipt), "checkpoint": digest(checkpoint)}
    assert pin == lock["fits"][str(seed)]
    model, tokenizer = load_registered_model(root)
    stack = CacheIndependentLinear(model, "linear", seed=seed, layers=layers_for(model))
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = artifact["identity"]
    assert (identity["seed"], identity["arm"]) == (seed, "linear")
    stack.modules.load_state_dict(artifact["adapter"])
    stack.modules.eval()
    try:
        for task, count in TASKS.items():
            src, cases = load_cases(root / "data", task)
            assert len(cases) == count and digest(src) == lock["tasks"][task]["inputs_sha256"]
            path = work / f"{task}-{key(seed, LOW_RATE_KL_RECIPE, 'linear')}.json"
            if path.exists():
                meta = read(path)["metadata"]
                assert (meta["manifest_sha256"], meta["adapter_sha256"]) == (digest(manifest), pin["checkpoint"])
                continue
            score_task(root / "data", path, task, 64, model, tokenizer, stack, {
                "protocol": PROTOCOL, "manifest_sha256": digest(manifest), "model": LLAMA_ID,
                "revision": LLAMA_REVISION, "task": task, "seed": seed, "arm": "linear",
                "adapter_sha256": pin["checkpoint"], "training": identity, "recipe": LOW_RATE_KL_RECIPE,
                "new_trainable_parameters": sum(p.numel() for p in stack.modules.parameters()),
                "model_fingerprints": identity["model_fingerprints"],
            })
    finally:
        stack.close()


def summary(work, reference, output):
    from summarize_kam_adapter_preservation import difference

    manifest = work / "linear-standard-manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    raw = {manifest.stem: digest(manifest)}
    results = {}
    for task, count in TASKS.items():
        sets = {}
        prompts = None
        for arm in ("pretrained", "kam", "dot", "linear"):
            values = []
            for seed in (0,) if arm == "pretrained" else SEEDS:
                p = classic_file(work if arm == "linear" else reference, task, seed, arm)
                r = read(p)
                metadata, records = r["metadata"], r["records"]
                if arm == "linear":
                    assert metadata["manifest_sha256"] == digest(manifest)
                    assert metadata["adapter_sha256"] == lock["fits"][str(seed)]["checkpoint"]
                else:
                    assert digest(p) == lock["tasks"][task]["baselines"][p.stem]
                assert metadata["gpu"] == DEVICE and metadata["source_sha256"] == lock["tasks"][task]["inputs_sha256"]
                if task in CODE:
                    assert metadata["sandbox_sha256"] == lock["sandbox"]
                assert [x["index"] for x in records] == list(range(count))
                lengths = [x["prompt_tokens"] for x in records]
                if prompts is None:
                    prompts = lengths
                assert lengths == prompts
                values.append([bool(x["correct"]) for x in records])
                raw[p.stem] = digest(p)
            sets[arm] = np.asarray(values)
        results[task] = {"n": count, "arms": {k: float(x.mean()) for k, x in sets.items()},
                         "linear_minus_dot": difference(sets["linear"], sets["dot"]),
                         "linear_minus_kam": difference(sets["linear"], sets["kam"])}
    primary = all(r["linear_minus_dot"]["paired_item_bootstrap95_given_seeds"][0] >= MARGIN for r in results.values())
    write_json(output, {"protocol": PROTOCOL, "tasks": results, "noninferiority_gate": primary, "raw_sha256": raw})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("freeze", "run", "summary"))
    ap.add_argument("work", type=Path)
    for arg in ("owner", "model", "previous", "reference", "output"):
        ap.add_argument(f"--{arg}", type=Path)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    if args.phase == "freeze":
        freeze(args.work, args.owner, args.previous)
    elif args.phase == "run":
        run(args.work, args.owner, args.model, args.seed)
    else:
        summary(args.work, args.reference, args.output)
