#!/usr/bin/env python3
"""Fit and cross hard and dense static support weighting on exact paired exposures."""

import argparse
from math import exp, expm1
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from types import MethodType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_fixed_support_ablation import DOMAINS, STRIDE, TARGETS
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-static-router-fit-and-read-factorial-v1"
MODES = ("hard", "dense")
FIT_SOURCE = "879b9e4e1a82b768e1105904fa44409211a6ef39772f9d17b38e9273c9363241"
EXPOSURE_FIELDS = ("layers", "model", "revision", "peak_lr", "kl_weight", "train_tokens",
                   "exposure_sha256", "token_manifest_sha256", "new_trainable_parameters")


def dense_forward(module, x):
    import torch
    from torch.nn.functional import rms_norm

    z = module.down(rms_norm(x, (x.shape[-1],)))
    scores = z @ module.keys.T
    weights = scores.softmax(dim=-1)
    with torch.autocast(device_type=z.device.type, enabled=False):
        value = weights.float() @ module.experts.values.float()
    return x + module.up(value).to(x.dtype)


def install_dense(stack):
    for module in stack.modules:
        assert len(module.keys) == 256 and module.router.top_k == 4
        module.forward = MethodType(dense_forward, module)


def dense_stack(model, arm, **kwargs):
    from kam_pretrained_adapters import AdapterStack

    stack = AdapterStack(model, arm, **kwargs)
    install_dense(stack)
    return stack


def freeze(work, holdout, reuse_fit_source=None):
    source = holdout / "support-ablation-manifest.json"
    files = holdout / "support-ablation-inputs.json"
    source_sha = digest(Path(__file__))
    write_json(work / "static-router-manifest.json",
               {"protocol": PROTOCOL, "source_sha256": source_sha, "fit_source_sha256": reuse_fit_source or source_sha, "data_sha256": digest(source),
                "inputs_sha256": digest(files), "pairs": list(SEEDS), "fit_modes": MODES,
                "read_modes": MODES, "recipe": LOW_RATE_KL_RECIPE})


def run(work, original, holdout, index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from eval_kam_adapter_preservation import load_checkpoint
    from kam_pretrained_adapters import mixed_precision, AdapterStack
    from train_kam_adapter_preservation import train

    assert torch.cuda.get_device_name() == DEVICE
    path = work / "static-router-manifest.json"
    spec = read(path)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    assert spec["pairs"] == list(SEEDS) and spec["recipe"] == LOW_RATE_KL_RECIPE
    seed = SEEDS[index]
    source = holdout / "support-ablation-manifest.json"
    data = holdout / "support-ablation-inputs.json"
    assert spec["data_sha256"] == digest(source) and spec["inputs_sha256"] == digest(data)
    holdout_info, cases = read(source), read(data)
    assert holdout_info["inputs_sha256"] == digest(data)
    originals = {a: read(original / f"train-{key(seed, LOW_RATE_KL_RECIPE, a)}.json") for a in ("kam", "dot")}
    fit_info, location = {}, {}
    for fit in MODES:
        label = key(seed, LOW_RATE_KL_RECIPE, "kam")
        target = work / f"seed-{seed}-{fit}"
        target.mkdir(exist_ok=True)
        inputs = [original / name for name in ("model", "model-sha256.txt", "model-origin.txt", "token-manifest.json")]
        inputs.extend(original.glob("*.u32"))
        for refs in inputs:
            link = target / refs.name
            if not link.is_symlink():
                link.symlink_to(refs)
            assert link.resolve() == refs.resolve()
        raw = target / f"train-{label}.json"
        expected_fit_source = spec["fit_source_sha256"]
        if not raw.exists():
            assert expected_fit_source == spec["source_sha256"], f"Missing locked fit: {raw}"
            factory = dense_stack if fit == "dense" else AdapterStack
            train(target, seed, LOW_RATE_KL_RECIPE, "kam", adapter_factory=factory,
                  intervention={"protocol": PROTOCOL, "source_sha256": expected_fit_source, "fit": fit})
        fit_info[fit] = read(raw)
        for field in EXPOSURE_FIELDS:
            assert fit_info[fit][field] == originals["kam"][field] == originals["dot"][field], field
        assert fit_info[fit]["intervention"] == {"protocol": PROTOCOL, "source_sha256": expected_fit_source, "fit": fit}
        copyfile(raw, work / f"static-router-fit-{index}-{fit}.json")
        location[fit] = target
        torch.cuda.empty_cache()

    model, _, stack, dot = load_checkpoint(original, seed, LOW_RATE_KL_RECIPE, "dot")
    assert dot["adapter_sha256"] == originals["dot"]["adapter_sha256"]
    assert dot["adapter_sha256"] == digest(original / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, 'dot')}.pt")
    material = {k: torch.tensor([r["tokens"] for r in cases[k]], device="cuda") for k in DOMAINS}
    for k in DOMAINS:
        assert [(r["id"], keyed(r["tokens"])) for r in cases[k]] == [
            (r["id"], r["digest"]) for r in holdout_info["checks"][k]
        ]

    def score(ids):
        hidden = model.model(input_ids=ids[:-1][None, :], use_cache=False).last_hidden_state[0, -TARGETS:]
        values = [cross_entropy(model.lm_head(chunk).float(), gold, reduction="sum").double()
                  for chunk, gold in zip(hidden.split(STRIDE), ids[-TARGETS:].split(STRIDE), strict=True)]
        return float(torch.stack(values).sum())

    def panel():
        # Fresh autocast per state is required when a fitted checkpoint is swapped.
        with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            score(material[DOMAINS[0]][0])
            started = perf_counter()
            result = {k: [score(row) for row in material[k]] for k in DOMAINS}
            return {"nll": result, "seconds": perf_counter() - started}

    results = {"dot": panel()}
    stack.close()
    from kam_adapter_preservation import layers_for
    stack = AdapterStack(model, "kam", seed=seed, layers=layers_for(model))
    native = [m.forward for m in stack.modules]
    for fit in MODES:
        artifact = location[fit] / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, 'kam')}.pt"
        assert digest(artifact) == fit_info[fit]["adapter_sha256"]
        content = torch.load(artifact, map_location="cpu", weights_only=True)
        assert content["identity"]["intervention"]["fit"] == fit
        stack.modules.load_state_dict(content["adapter"])
        for infer in MODES:
            for module, forward in zip(stack.modules, native, strict=True):
                module.forward = forward
            if infer == "dense":
                install_dense(stack)
            results[f"{fit}/{infer}"] = panel()
    stack.close()
    write_json(work / f"static-router-evaluation-{index}.json",
               {"protocol": PROTOCOL, "source_sha256": spec["source_sha256"], "manifest_sha256": digest(path),
                "index": index, "gpu": DEVICE, "torch": str(torch.__version__),
                "dot_pin": dot["adapter_sha256"], "fit_pins": {k: v["adapter_sha256"] for k,v in fit_info.items()},
                "ids": {k: [r["id"] for r in cases[k]] for k in DOMAINS}, "results": results})


def report(work, holdout, output):
    path = work / "static-router-manifest.json"
    spec = read(path)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    parent = holdout / "support-ablation-summary.json"
    original = read(parent)
    source = holdout / "support-ablation-manifest.json"
    assert spec["data_sha256"] == digest(source)
    order = read(source)["checks"]
    signed = {path.stem: digest(path)}
    packets = []
    fits = []
    for i in range(len(SEEDS)):
        raw = work / f"static-router-evaluation-{i}.json"
        r = read(raw)
        assert r["index"] == i and r["manifest_sha256"] == digest(path) and r["source_sha256"] == spec["source_sha256"]
        assert r["ids"] == {k: [v["id"] for v in order[k]] for k in DOMAINS}
        for mode in MODES:
            p = work / f"static-router-fit-{i}-{mode}.json"
            fit = read(p)
            assert fit["seed"] == SEEDS[i] and fit["adapter_sha256"] == r["fit_pins"][mode]
            assert fit["intervention"]["fit"] == mode and fit["intervention"]["source_sha256"] == spec["fit_source_sha256"]
            signed[p.stem] = digest(p)
        signed[raw.stem] = digest(raw)
        packets.append(r["results"])
        fits.append(r["fit_pins"])
    output_results = {}
    rng = np.random.default_rng(9301)
    for domain in DOMAINS:
        values = {k: np.array([p[k]["nll"][domain] for p in packets]) / TARGETS for k in packets[0]}
        n = values["dot"].shape[1]
        assert all(v.shape == (3,n) and np.isfinite(v).all() for v in values.values())
        sampled = rng.integers(0,n,size=(10000,n))
        def contrast(delta):
            effect = delta.mean(axis=0)
            return {"mean_log_delta": float(effect.mean()), "mean_relative": expm1(effect.mean()),
                    "paired95_relative": np.expm1(np.quantile(effect[sampled].mean(axis=1),(.025,.975))).tolist(),
                    "seed_relative": np.expm1(delta.mean(axis=1)).tolist()}
        output_results[domain] = {
            "ppl": {k: exp(v.mean()) for k,v in values.items()},
            "matched_dense_vs_hard": contrast(values["dense/dense"]-values["hard/hard"]),
            "dense_read_on_hard_fit": contrast(values["hard/dense"]-values["hard/hard"]),
            "hard_read_on_dense_fit": contrast(values["dense/hard"]-values["dense/dense"]),
            "matched_dense_vs_dot": contrast(values["dense/dense"]-values["dot"]),
            "fit_read_interaction": contrast((values["dense/dense"]-values["dense/hard"])
                                             -(values["hard/dense"]-values["hard/hard"]))
        }
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signed, "parent_ablation_sha256": digest(parent),
                        "parent_ablation_protocol": original["protocol"], "fit_pins": fits, "results": output_results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for mode, columns in (("freeze", ("work", "holdout")), ("run", ("work", "original", "holdout")),
                          ("summary", ("work", "holdout", "output"))):
        cmd = actions.add_parser(mode)
        for field in columns:
            cmd.add_argument(field, type=Path)
        if mode == "freeze":
            cmd.add_argument("--reuse-fit-source", choices=[FIT_SOURCE])
        if mode == "run":
            cmd.add_argument("index", type=int, choices=range(len(SEEDS)))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.work, args.holdout, args.reuse_fit_source)
    elif args.action == "run":
        run(args.work, args.original, args.holdout, args.index)
    else:
        report(args.work, args.holdout, args.output)
