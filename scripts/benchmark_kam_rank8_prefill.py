#!/usr/bin/env python3
"""Time the same fitted full and rank-eight adapters on shared prefill requests."""

import argparse
from pathlib import Path
from time import perf_counter
from types import MethodType

import numpy as np

from audit_kam_natural_data import digest
from benchmark_kam_adapter_portable_latency import DEVICES, SUFFIX, WIDTHS
from eval_kam_linear_full_corpora import linear_files
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-rank8-prefill-v1"
SEED = 731221
RANK = 8
REPEATS = 3
MIN_SPEEDUP = .05


def freeze(work, owner, portable, govreport):
    previous = portable / "portable-adapter-manifest.json"
    spec = read(previous)
    tape = govreport / "govreport-tokens.u32"
    receipt, checkpoint = linear_files(owner, SEED)
    assert digest(tape) == spec["govreport_tokens_sha256"]
    assert read(receipt)["checkpoint_sha256"] == digest(checkpoint)
    write_json(work / "rank8-prefill-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "portable_sha256": digest(previous),
        "checkpoint_sha256": digest(checkpoint), "fit_receipt_sha256": digest(receipt),
        "model_sha256": spec["model_sha256"], "tape_sha256": spec["govreport_tokens_sha256"],
        "contexts": WIDTHS, "rank": RANK, "seed": SEED, "records": spec["records"],
        "devices": DEVICES, "paired_repeats": REPEATS, "min_speedup": MIN_SPEEDUP,
    })


def run(work, owner, root, govreport, hardware):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from audit_kam_linear_rank_truncation import factors
    from audit_kam_llama_local_rank import RankStack
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import mixed_precision

    mark = work / "rank8-prefill-manifest.json"
    spec = read(mark)
    assert spec["source_sha256"] == digest(Path(__file__)) and spec["protocol"] == PROTOCOL
    assert spec["model_sha256"] == digest(root / "model-sha256.txt")
    assert torch.cuda.get_device_name() == DEVICES[hardware]
    receipt, checkpoint = linear_files(owner, SEED)
    assert (spec["checkpoint_sha256"], spec["fit_receipt_sha256"]) == (digest(checkpoint), digest(receipt))
    tape = govreport / "govreport-tokens.u32"
    assert digest(tape) == spec["tape_sha256"]
    tokens = np.memmap(tape, mode="r", dtype="<u4")
    requests = torch.as_tensor(np.stack([tokens[r["start"]:r["start"] + max(WIDTHS) + 1]
                                         for r in spec["records"]]).astype(np.int64), device="cuda")
    model, _ = load_registered_model(root)
    stack = RankStack(model, "linear", seed=SEED, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["adapter"])
    stack.modules.eval()
    originals = [mod.forward for mod in stack.modules]
    compact = []
    with torch.no_grad():
        for mod in stack.modules:
            joined = mod.out.weight.double() @ mod.in_projection.weight.double() @ mod.down.weight.double()
            upper, lower = (x.float() for x in factors(mod.up.weight.double(), joined, (RANK,))[RANK])

            def forward(_module, states, up=upper, down=lower):
                normalized = F.rms_norm(states, (states.shape[-1],))
                return states + F.linear(F.linear(normalized, down), up).to(states.dtype)

            compact.append(MethodType(forward, mod))
    def losses(request):
        hidden = model.model(input_ids=request[None,:-1], use_cache=False).last_hidden_state[0,-SUFFIX:]
        return F.cross_entropy(model.lm_head(hidden).float(), request[-SUFFIX:], reduction="none")

    rng = np.random.default_rng(582077)
    results = {}
    try:
        with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for width in WIDTHS:
                rows = []
                for case in rng.permutation(len(requests)).tolist():
                    ask = requests[case, :width + 1]
                    observations = {"linear": [], "rank8": []}
                    for repeat in range(REPEATS + (not rows)):
                        previous = {}
                        for variant in rng.permutation(("linear", "rank8")).tolist():
                            forwards = originals if variant == "linear" else compact
                            for mod, method in zip(stack.modules, forwards, strict=True):
                                mod.forward = method
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            resident = torch.cuda.memory_allocated()
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            before = perf_counter()
                            start.record()
                            score = losses(ask)
                            end.record()
                            end.synchronize()
                            wall = (perf_counter() - before) * 1000
                            if rows or repeat:
                                observations[variant].append([wall, start.elapsed_time(end),
                                            torch.cuda.max_memory_allocated() - resident])
                            previous[variant] = score
                        if not rows and not repeat:
                            continue
                        assert torch.isfinite(previous["linear"]).all().item()
                        assert torch.isfinite(previous["rank8"]).all().item()
                    rows.append({"case": case, "timing": observations})
                results[str(width)] = sorted(rows, key=lambda item: item["case"])
    finally:
        for mod, method in zip(stack.modules, originals, strict=True):
            mod.forward = method
        stack.close()
    write_json(work / f"rank8-prefill-{hardware}.json", {
        "manifest_sha256": digest(mark), "checkpoint_sha256": digest(checkpoint),
        "device": DEVICES[hardware], "results": results,
    })


def summary(work, output):
    manifest = work / "rank8-prefill-manifest.json"
    spec = read(manifest)
    assert spec["source_sha256"] == digest(Path(__file__))
    raw = {manifest.stem: digest(manifest)}
    rng = np.random.default_rng(582077)
    n = len(spec["records"])
    draws = rng.integers(n, size=(10000, n))
    results = {}
    for code, device in DEVICES.items():
        p = work / f"rank8-prefill-{code}.json"
        data = read(p)
        assert data["device"] == device and data["manifest_sha256"] == digest(manifest)
        assert data["checkpoint_sha256"] == spec["checkpoint_sha256"]
        raw[p.stem] = digest(p)
        for width, cases in data["results"].items():
            assert [r["case"] for r in cases] == list(range(n))
            values = np.asarray([[r["timing"][name] for r in cases] for name in ("linear", "rank8")])
            assert values.shape == (2, n, REPEATS, 3) and np.isfinite(values).all()
            v = np.median(values, axis=2)
            gain = 1 - v[1,:,0] / v[0,:,0]
            point = float(np.median(gain))
            bounds = np.quantile(np.median(gain[draws], axis=1), (.025, .975)).tolist()
            results.setdefault(code,{})[width] = {
                "linear_then_rank8": {
                    "wall_p50_p95_ms": np.quantile(v[:,:,0], (.5, .95), axis=1).T.tolist(),
                    "cuda_p50_p95_ms": np.quantile(v[:,:,1], (.5, .95), axis=1).T.tolist(),
                    "median_peak_added_bytes": np.median(v[:,:,2], axis=1).tolist(),
                },
                "relative_paired_time_gain": point, "relative_paired95": bounds,
                "practical_speed_gate": point >= MIN_SPEEDUP and bounds[0] > 0,
            }
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    for key in ("owner", "model", "govreport", "portable", "output"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--hardware", choices=DEVICES)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work, args.owner, args.portable, args.govreport)
    elif args.phase == "run":
        run(args.work, args.owner, args.model, args.govreport, args.hardware)
    else:
        summary(args.work, args.output)
