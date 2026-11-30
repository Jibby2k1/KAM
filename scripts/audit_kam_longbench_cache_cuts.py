#!/usr/bin/env python3
"""Localize choice drift in a single physical KV prefill and its suffix."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_quality_four_branch import FourWayReader, aligned, top
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-longbench-cache-cut-attribution-v1"
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
SHARDS = 2
CUTS = {"offset-native": None, "offset-6144": 6144, "offset-4096": 4096}
MODES = ("flash", "two-part", *CUTS, "offset-reference-prefix")


def freeze(work, parent):
    spec = parent / "cache-check-manifest.json"
    rows = {r["id"]: r for r in read(spec)["cases"]}
    samples = {"disagreement": [], "close-agreement": [], "clear-agreement": []}
    raw = {spec.stem: digest(spec)}
    necessary = []
    for k in range(2):
        path = parent / f"cache-check-rtx6000-{k}.json"
        raw[path.stem] = digest(path)
        for case in read(path)["rows"]:
            runs = case["arms"]
            outcomes = []
            for ref, shared in zip(runs["flash"], runs["full-guard"], strict=True):
                mismatch = top(aligned(ref["result"])) != top(aligned(shared["shared"]))
                if mismatch:
                    assert shared["full_check"] and top(aligned(shared["result"])) == top(aligned(ref["result"]))
                necessary.append(shared["ms"] if mismatch else 0.)
                outcomes.append(mismatch)
            assert len(set(outcomes)) == 1
            is_close = runs["full-guard"][0]["close"]
            case_type = "disagreement" if outcomes[0] else ("close-agreement" if is_close else "clear-agreement")
            samples[case_type].append(rows[case["id"]])
    count = len(samples["disagreement"])
    assert count == 26 and len(necessary) == 880
    groups = {}
    for case_type, pool in samples.items():
        groups[case_type] = sorted(pool, key=lambda r: stable(PROTOCOL + r["id"]))[:count]
        assert len(groups[case_type]) == count
    panel = [{**row, "group": name} for items in zip(*groups.values(), strict=True)
             for name, row in zip(groups, items, strict=True)]
    write_json(work / "cache-cut-manifest.json",
               {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "parent_sha256": digest(spec),
                "parent_receipts": raw, "modes": MODES, "cases": panel})
    write_json(work / "cache-cut-floor.json",
               {"protocol": PROTOCOL, "raw_sha256": raw, "replay_required_trials": sum(x > 0 for x in necessary),
                "trials": len(necessary), "reference_disagreements": count,
                "conservative_p95_ms": float(np.quantile(necessary, .95))})


def offset_attention(q, k, v, past_k, past_v, scale=None):
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention.bias import causal_lower_right
    from torch.nn.attention import SDPBackend, sdpa_kernel

    keys = torch.cat((past_k.expand(k.size(0), -1, -1, -1), k), dim=-2)
    values = torch.cat((past_v.expand(v.size(0), -1, -1, -1), v), dim=-2)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return scaled_dot_product_attention(q, keys, values,
                                            attn_mask=causal_lower_right(q.size(-2), keys.size(-2)),
                                            scale=scale, enable_gqa=q.size(1) != k.size(1))


class CutReader(FourWayReader):
    def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        assert mask is None and dropout == 0. and module.is_causal
        index = module.layer_idx
        if self.capture_at is not None:
            assert self.prefill and index not in self.keys
            self.keys[index] = (k[:1, :, :self.capture_at].contiguous(), v[:1, :, :self.capture_at].contiguous())
            return self.original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
        if self.prefill or self.mode == "two-part":
            return super().forward(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
        assert len(self.keys) == self.layers
        output = offset_attention(q, k, v, *self.keys[index], scaling)
        return output.transpose(1, 2).contiguous(), None


def check():
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import profile, ProfilerActivity

    torch.manual_seed(642007)
    shapes = ((4, 32, 256, 128), (4, 8, 256, 128), (4, 8, 256, 128))
    q, k, v = [torch.randn(s, device="cuda", dtype=torch.bfloat16) for s in shapes]
    cut = 173
    for obj in (k, v):
        obj[:, :, :cut] = obj[:1, :, :cut].clone()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        reference = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)[..., cut:, :]
    args = (q[..., cut:, :], k[..., cut:, :], v[..., cut:, :], k[:1, :, :cut], v[:1, :, :cut])
    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        measured = offset_attention(*args)
    ops = {e.key for e in profiler.key_averages()}
    assert "aten::_scaled_dot_product_flash_attention" in ops, sorted(ops)
    error = float((measured.float() - reference.float()).abs().max())
    assert error <= .008, error
    edited = list(args)
    edited[2] = args[2].clone()
    edited[2][2].fill_(10)
    altered = offset_attention(*edited)
    assert torch.equal(measured[[0, 1, 3]], altered[[0, 1, 3]])
    return {"max_abs_difference": error, "exact_fraction": float((measured == reference).float().mean()),
            "sibling_isolation": True, "flash_operator_observed": True}


def run(work, root, original, shard):
    import torch
    from torch.nn.functional import linear
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_adapter_preservation import load_registered_model, model_identity

    assert torch.cuda.get_device_name() == DEVICE, torch.cuda.get_device_name()
    path = work / "cache-cut-manifest.json"
    spec = read(path)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    parent = original / "cache-check-manifest.json"
    material = original / "cache-check-inputs.json"
    assert spec["parent_sha256"] == digest(parent)
    parent_spec = read(parent)
    assert parent_spec["input_sha256"] == digest(material)
    assert parent_spec["tokenizer_sha256"] == digest(root / "model" / "tokenizer.json")
    cases = {r["id"]: r for r in read(material)}
    model, codec = load_registered_model(root)
    letters = [codec.encode(s, add_special_tokens=False) for s in "ABCD"]
    assert all(len(x) == 1 for x in letters) and len({x[0] for x in letters}) == 4
    basis = model.lm_head.weight.index_select(0, torch.tensor([x[0] for x in letters], device="cuda"))
    reader = CutReader(model)

    def invoke(mode, whole, native):
        if mode == "flash":
            return linear(model.model(input_ids=whole, use_cache=False).last_hidden_state[:, -1], basis).float().tolist()
        cut = CUTS.get(mode) or native
        pos = torch.arange(cut, whole.size(1), device="cuda")[None, :]
        with reader.installed():
            reader.mode = mode
            reader.capture_at = cut if mode == "offset-reference-prefix" else None
            prefix = whole if reader.capture_at is not None else whole[:1, :cut]
            model.model(input_ids=prefix, use_cache=False)
            reader.capture_at = None
            reader.prefill = False
            hidden = model.model(input_ids=whole[:, cut:], position_ids=pos, use_cache=False).last_hidden_state
            return linear(hidden[:, -1], basis).float().tolist()

    reports = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        audit = check()
        for number, row in enumerate(spec["cases"][shard::SHARDS]):
            case = cases[row["id"]]
            width = len(case["prefix"])
            surface = [case["prefix"] + s for s in case["suffixes"]]
            assert keyed(surface) == row["digest"] and width >= 6144
            whole = torch.tensor(surface, device="cuda")
            assert whole.shape == (4, row["width"])
            if number == 0:
                for mode in MODES:
                    invoke(mode, whole, width)
            at = (number + shard) % len(MODES)
            result = {}
            for mode in MODES[at:] + MODES[:at]:
                torch.cuda.synchronize()
                resident = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                values = invoke(mode, whole, width)
                elapsed = 1000 * (perf_counter() - start)
                assert np.isfinite(values).all()
                result[mode] = {"logits": values, "ms": elapsed,
                                "peak_bytes": torch.cuda.max_memory_allocated() - resident}
            reports.append({"id": row["id"], "scores": result})
    write_json(work / f"cache-cut-rtx-{shard}.json",
               {"protocol": PROTOCOL, "source_sha256": spec["source_sha256"], "manifest_sha256": digest(path),
                "model": list(model_identity(root)[:2]), "gpu": DEVICE, "torch": str(torch.__version__),
                "audit": audit, "shard": shard, "results": reports})


def summary(work, parent, output):
    path = work / "cache-cut-manifest.json"
    spec = read(path)
    assert spec["source_sha256"] == digest(Path(__file__)) and spec["protocol"] == PROTOCOL
    old = {}
    for k in range(2):
        legacy = parent / f"cache-check-rtx6000-{k}.json"
        assert spec["parent_receipts"][legacy.stem] == digest(legacy)
        old.update({r["id"]: r["arms"] for r in read(legacy)["rows"]})
    runs, raw = {}, {path.stem: digest(path)}
    for shard in range(SHARDS):
        q = work / f"cache-cut-rtx-{shard}.json"
        packet = read(q)
        assert packet["manifest_sha256"] == digest(path) and packet["source_sha256"] == spec["source_sha256"]
        assert packet["shard"] == shard and packet["gpu"] == DEVICE
        assert [r["id"] for r in packet["results"]] == [r["id"] for r in spec["cases"][shard::SHARDS]]
        runs.update({r["id"]: r["scores"] for r in packet["results"]})
        raw[q.stem] = digest(q)
    for k, by_method in runs.items():
        for method, field, previous in (("flash", "result", "flash"), ("two-part", "shared", "full-guard")):
            now = aligned(by_method[method]["logits"])
            before = aligned(old[k][previous][0][field])
            assert np.max(np.abs(now - before)) == 0., (k, method, now, before)
    stats = {}
    for mode in MODES:
        profile = {}
        for group in sorted({r["group"] for r in spec["cases"]}):
            selected = [runs[r["id"]] for r in spec["cases"] if r["group"] == group]
            fresh = [aligned(r[mode]["logits"]) for r in selected]
            ref = [aligned(r["flash"]["logits"]) for r in selected]
            error = np.max(np.abs(np.asarray(fresh) - ref), axis=1)
            profile[group] = {"count": len(selected), "mismatches": sum(top(x) != top(y) for x,y in zip(fresh,ref,strict=True)),
                              "median_max_choice_score_error": float(np.median(error))}
        stats[mode] = {"groups": profile,
                       "p50_p95_ms": np.quantile([r[mode]["ms"] for r in runs.values()], (.5,.95)).tolist(),
                       "peak_p50_bytes": float(np.median([r[mode]["peak_bytes"] for r in runs.values()]))}
    candidates = {mode: x["groups"]["disagreement"]["mismatches"] for mode, x in stats.items() if mode in CUTS}
    gate = [mode for mode, n in candidates.items() if n <= 13
            and all(stats[mode]["groups"][k]["mismatches"] <= 1 for k in ("close-agreement", "clear-agreement"))
            and stats[mode]["p50_p95_ms"][1] <= .9 * stats["flash"]["p50_p95_ms"][1]]
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "parent_sha256": spec["parent_receipts"],
                        "replay_exact": True, "stats": stats, "fresh_recheck_candidates": gate})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for mode, args in (("freeze", ("work", "parent")), ("run", ("work", "root", "parent")),
                       ("summary", ("work", "parent", "output"))):
        cmd = modes.add_parser(mode)
        for name in args:
            cmd.add_argument(name, type=Path)
        if mode == "run":
            cmd.add_argument("shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.work, args.parent)
    elif args.action == "run":
        run(args.work, args.root, args.parent, args.shard)
    else:
        summary(args.work, args.parent, args.output)
