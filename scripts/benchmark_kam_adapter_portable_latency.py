#!/usr/bin/env python3
"""Compare matched-adapter prefill in a shared measurement loop on RTX and L4."""

import argparse
from itertools import cycle, product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_kam_llama_local_mixers import ResearchStack
from audit_kam_natural_data import digest
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import AdapterStack, mixed_precision
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-adapter-portable-latency-v1"
DEVICES = {"rtx": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "l4": "NVIDIA L4"}
WIDTHS = (4096, 8192)
FIXTURE_N = 24
SUFFIX = 128
POLICIES = ("base", "dot", "mlp", "bank-checked", "bank-generated")
GPU_METRICS = ("wall_ms", "cuda_ms", "peak_added_bytes")


def artifact(model, owner, arm, seed):
    if arm == "mlp":
        home = owner / f"{seed}-mlp"
        r = owner / f"llama-local-mixer-{seed}-mlp.json"
        expected = read(r)["fit"]["adapter_sha256"]
    else:
        home = model
        r = model / f"train-{key(seed, LOW_RATE_KL_RECIPE, arm)}.json"
        expected = read(r)["adapter_sha256"]
    f = home / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, arm)}.pt"
    assert digest(f) == expected
    return f, r


def freeze(work, model, owner, govreport):
    mark = govreport / "govreport-ppl-manifest.json"
    tokens = govreport / "govreport-tokens.u32"
    lock = read(mark)
    assert digest(tokens) == lock["inputs_sha256"]
    candidates = [q for q in lock["reports"] if q["tokens"] >= max(WIDTHS) + 1]
    rng = np.random.default_rng(577397)
    selected = [candidates[i] for i in sorted(rng.choice(len(candidates), size=FIXTURE_N, replace=False))]
    figures = []
    for q in selected:
        offset = int(rng.integers(0, q["tokens"] - max(WIDTHS)))
        figures.append({"id": q["id"], "start": q["start"] + offset, "source_sha256": q["document_sha256"]})
    pins = {}
    for seed, arm in product(SEEDS, ("kam", "dot", "mlp")):
        a, b = artifact(model, owner, arm, seed)
        pins[f"{seed}-{arm}"] = {"checkpoint_sha256": digest(a), "fit_sha256": digest(b)}
    write_json(work / "portable-adapter-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "model_sha256": digest(model / "model-sha256.txt"),
        "govreport_manifest_sha256": digest(mark), "govreport_tokens_sha256": digest(tokens), "records": figures,
        "fit_pins": pins, "contexts": WIDTHS, "score_labels_per_window": SUFFIX, "devices": DEVICES,
        "policies": POLICIES, "repeats": 2, "minimum_wall_reduction": .05,
    })


def run(work, root, owner, govreport, hardware, seed):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_adapter_preservation import layers_for, load_registered_model

    f = work / "portable-adapter-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["model_sha256"] == digest(root / "model-sha256.txt")
    assert torch.cuda.get_device_name() == DEVICES[hardware] == lock["devices"][hardware]
    mark, tokens = govreport / "govreport-ppl-manifest.json", govreport / "govreport-tokens.u32"
    assert digest(mark) == lock["govreport_manifest_sha256"] and digest(tokens) == lock["govreport_tokens_sha256"]
    backbone, _ = load_registered_model(root)
    arms = {}
    for arm in ("kam", "dot", "mlp"):
        p, r = artifact(root, owner, arm, seed)
        assert {"checkpoint_sha256": digest(p), "fit_sha256": digest(r)} == lock["fit_pins"][f"{seed}-{arm}"]
        factory = ResearchStack if arm == "mlp" else AdapterStack
        stack = factory(backbone, arm, seed=seed, layers=layers_for(backbone))
        stack.modules.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["adapter"])
        stack.modules.eval()
        stack.reset()
        stack.active = False
        arms[arm] = stack
    tape = np.memmap(tokens, mode="r", dtype="<u4")
    requests = torch.as_tensor(np.stack([tape[i["start"]:i["start"] + max(WIDTHS) + 1]
                                         for i in lock["records"]]).astype(np.int64), device="cuda")
    operations = {"base": None, "dot": "dot", "mlp": "mlp", "bank-checked": "kam", "bank-generated": "kam"}

    def switch(policy):
        for key, a in arms.items():
            a.active = key == operations[policy]
        for layer in arms["kam"].modules:
            layer.router.validate_generated_indices = policy == "bank-checked"

    def prefill(sequence):
        hs = backbone.model(input_ids=sequence[None, :-1], use_cache=False).last_hidden_state[0, -SUFFIX:]
        logits = backbone.lm_head(hs).float()
        return F.cross_entropy(logits, sequence[-SUFFIX:], reduction="none")

    rng = np.random.default_rng(seed + 577397)
    results = {}
    with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for width in WIDTHS:
            for policy in POLICIES:
                switch(policy)
                prefill(requests[0, :width + 1]).mean().item()
            records = []
            # Latin rotation balances the within-request position of each policy.
            bases = rng.permutation(len(POLICIES))
            order = cycle(bases.tolist())
            for case in rng.permutation(len(requests)).tolist():
                row = requests[case, :width + 1]
                vals = {mode: [] for mode in POLICIES}
                exact = None
                for repeat in range(lock["repeats"]):
                    start = next(order)
                    modes = POLICIES[start:] + POLICIES[:start]
                    if repeat:
                        modes = modes[::-1]
                    seen = {}
                    for mode in modes:
                        switch(mode)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        active = torch.cuda.memory_allocated()
                        a = torch.cuda.Event(enable_timing=True)
                        b = torch.cuda.Event(enable_timing=True)
                        begin = perf_counter()
                        a.record()
                        losses = prefill(row)
                        b.record()
                        b.synchronize()
                        wall = (perf_counter() - begin) * 1000
                        vals[mode].append({"wall_ms": wall, "cuda_ms": a.elapsed_time(b),
                                           "peak_added_bytes": torch.cuda.max_memory_allocated() - active})
                        if mode.startswith("bank-"):
                            seen[mode] = losses
                    parity = torch.equal(seen["bank-checked"], seen["bank-generated"])
                    assert parity, (width, case, seed, hardware)
                    exact = parity and (exact is None or exact)
                records.append({"case": case, "first_and_repeat_exact": exact, "measurements": vals})
            records.sort(key=lambda x: x["case"])
            results[str(width)] = records
    for a in arms.values():
        a.close()
    write_json(work / f"portable-adapter-{hardware}-{seed}.json", {"protocol": PROTOCOL,
               "manifest_sha256": digest(f), "seed": seed, "device": DEVICES[hardware], "device_code": hardware,
               "source_sha256": lock["source_sha256"], "results": results, "torch": str(torch.__version__)})


def summary(work, out):
    f = work / "portable-adapter-manifest.json"
    s = read(f)
    assert s["protocol"] == PROTOCOL and s["source_sha256"] == digest(Path(__file__))
    pins = {f.stem: digest(f)}
    results = {}
    for hardware, device in DEVICES.items():
        refs = []
        for seed in SEEDS:
            p = work / f"portable-adapter-{hardware}-{seed}.json"
            r = read(p)
            assert r["manifest_sha256"] == digest(f) and r["device"] == device and r["seed"] == seed
            assert r["source_sha256"] == s["source_sha256"] and r["protocol"] == PROTOCOL
            refs.append(r)
            pins[p.stem] = digest(p)
        by_width = {}
        rng = np.random.default_rng(577397)
        for w in map(str, WIDTHS):
            cells = [r["results"][w] for r in refs]
            assert all(len(x) == FIXTURE_N and all(t["first_and_repeat_exact"] for t in x) for x in cells)
            draws = rng.integers(FIXTURE_N, size=(10000, FIXTURE_N))
            def figures(policy, metric):
                r = np.asarray([[np.median([a[metric] for a in case["measurements"][policy]]) for case in cases]
                                for cases in cells])
                assert np.isfinite(r).all() and r.shape == (len(SEEDS), FIXTURE_N)
                return r
            reference = figures("bank-checked", "wall_ms")
            values = {}
            for arm in POLICIES:
                wall = figures(arm, "wall_ms")
                improvement = (1 - wall / reference).mean(axis=0)
                estimate = np.median(improvement)
                low, high = np.quantile(np.median(improvement[draws], axis=1), (.025, .975))
                values[arm] = {
                    "p50_p95_wall_ms": np.quantile(wall, (.5, .95)).tolist(),
                    "p50_p95_cuda_ms": np.quantile(figures(arm, "cuda_ms"), (.5, .95)).tolist(),
                    "p50_peak_added_bytes": float(np.median(figures(arm, "peak_added_bytes"))),
                    "median_paired_wall_reduction_from_checked": float(estimate), "paired95": [float(low), float(high)]}
            g = values["bank-generated"]
            by_width[w] = {"exact_scored_losses": len(SEEDS) * FIXTURE_N * s["repeats"] * SUFFIX,
                           "generated_path_5pct_gate": g["median_paired_wall_reduction_from_checked"] >= .05 and g["paired95"][0] > 0,
                           "policies": values}
        results[hardware] = by_width
    write_json(out, {"protocol": PROTOCOL, "raw_sha256": pins, "results": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "run", "summary"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--original", type=Path)
    cli.add_argument("--owner", type=Path)
    cli.add_argument("--govreport", type=Path)
    cli.add_argument("--hardware", choices=DEVICES)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.phase == "freeze":
        freeze(args.work, args.original, args.owner, args.govreport)
    elif args.phase == "run":
        run(args.work, args.original, args.owner, args.govreport, args.hardware, args.seed)
    else:
        summary(args.work, args.output)
