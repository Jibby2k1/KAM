#!/usr/bin/env python3
"""Replay attribution coverage and packed-FFN parity measurements."""
import argparse
import math
from pathlib import Path
from statistics import median

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_causal_proxy_tiles import timing

SHAPES = ("1x4096", "4x4096", "1x8192", "4x8192")
SCOPES = ("feed_forward", "backbone_attention_kernel", "backbone_attention", "live_adapter",
          "input_layernorm", "post_attention_layernorm", "final_norm", "embedding", "rotary", "lm_head",
          "outside_labelled_scopes")


def summarize(work, component_record):
    prior = read(component_record)
    hashes, outputs, identity = {}, {}, None
    for shape in SHAPES:
        paths = (work / f"prefill-breakdown-{shape}.json", work / f"packed-mlp-{shape}.json")
        detail, packed = map(read, paths)
        hashes.update({p.stem: digest(p) for p in paths})
        keynames = ("gpu", "seed", "shape", "checkpoint_sha256", "fixture_sha256")
        assert tuple(detail[k] for k in keynames) == tuple(packed[k] for k in keynames)
        assert (detail["seed"], detail["shape"], detail["gpu"], detail["fixture_sha256"]) == (
            SEEDS[0], shape, prior["gpu"], prior["fixture_sha256"])
        assert detail["config_sha256"] == packed["selection_sha256"] == prior["selection_sha256"]
        assert detail["protocol"] == "kam-prefill-unassigned-v1" and packed["protocol"] == "kam-packed-llama-mlp-v1"
        assert identity is None or identity == detail["checkpoint_sha256"]
        identity = detail["checkpoint_sha256"]
        out = {}
        assert set(detail["traces"]) == set(packed["results"]) == {"flash", "tuned"}
        for policy, traces in detail["traces"].items():
            assert len(traces) == 3
            for t in traces:
                assert math.isclose(sum(t["attached_scope_us"].values()), t["attached_us"], rel_tol=1e-9)
                assert min(t["cuda_us"], t["attached_us"], t["cuda_events"], t["attached_events"]) > 0
                assert set(t["attached_scope_us"]) <= set(SCOPES)
            share = {k: median(t["attached_scope_us"].get(k, 0) / t["attached_us"] for t in traces) for k in SCOPES}
            common_ops = set().union(*(t["unlabelled_cpu_ops_us"] for t in traces))
            top_ops = {k: median(t["unlabelled_cpu_ops_us"].get(k, 0) / 1000 for t in traces) for k in common_ops}
            row = packed["results"][policy]
            assert set(row["parity"]) == {str(i) for i in range(0, 8, int(shape.split("x")[0]))}
            checked = sum(r["values"] for r in row["parity"].values())
            passed = all(r["all_logits_equal"] for r in row["parity"].values())
            assert passed == (row["timing"] is not None) and checked == 16
            assert row["exact_values"] <= checked and (row["exact_values"] == checked) == passed
            delta = packed["resident_allocated_packed"] - packed["resident_allocated_before"]
            results = {"coverage": median(t["attached_us"] / t["cuda_us"] for t in traces),
                "shares_of_attached": share, "median_top_unlabelled_ops_ms": dict(sorted(top_ops.items(), key=lambda p: -p[1])[:10]),
                "packed": {"exact_values": row["exact_values"], "checked_values": checked, "passed": passed,
                           "max_abs_delta": max(r["max_abs_delta"] for r in row["parity"].values()),
                           "resident_allocated_delta_bytes": delta,
                           "timings": timing(row["timing"], 15) if passed else None}}
            out[policy] = results
        outputs[shape] = out
    return {"gpu": prior["gpu"], "checkpoint_sha256": identity, "raw_sha256": hashes, "shapes": outputs}


def summarize_fusion(work, component_record, *, preserve_tiny=False, reuse_gate=False):
    prior = read(component_record)
    hashes, outputs, identity = {}, {}, None
    preserve_tiny = preserve_tiny or reuse_gate
    stem = "fused-swiglu-corrected" if preserve_tiny else "fused-swiglu"
    protocol = "kam-bf16-swiglu-fusion-preserve-tiny-v1" if preserve_tiny else "kam-bf16-swiglu-fusion-v1"
    if reuse_gate:
        stem, protocol = "fused-swiglu-reuse", "kam-bf16-swiglu-gate-reuse-v1"
    for shape in SHAPES:
        path = work / f"{stem}-{shape}.json"
        raw = read(path)
        assert (raw["protocol"], raw["shape"], raw["gpu"]) == (protocol, shape, prior["gpu"])
        assert (raw["fixture_sha256"], raw["config_sha256"]) == (prior["fixture_sha256"], prior["selection_sha256"])
        assert identity is None or raw["checkpoint_sha256"] == identity
        identity = raw["checkpoint_sha256"]
        gate = raw["gate_audit"]
        assert gate["elements"] == 65280 and 0 <= gate["equal"] <= gate["elements"]
        gates = raw["scale_audits"] if preserve_tiny else {"1.0": gate}
        if preserve_tiny:
            assert gates["1.0"] == gate and len(gates) == 9
            assert all(r["elements"] == 65280 and 0 <= r["equal"] <= 65280 for r in gates.values())
        if reuse_gate:
            separate_gates = raw["out_of_place_scale_audits"]
            assert set(separate_gates) == set(gates)
        assert set(raw["outcomes"]) == {"flash", "tuned"}
        policies = {}
        for policy, report in raw["outcomes"].items():
            blocks = report["activations"]
            assert {r["layer"] for r in blocks} == {0,16,31}
            assert sum(r["elements"] for r in report["logits"]) == 16
            samples = {}
            for field in ("activations", "logits"):
                rows = report[field]
                assert all(0 <= r["equal"] <= r["elements"] and math.isfinite(r["max_abs_error"]) for r in rows)
                samples[field] = {"elements": sum(r["elements"] for r in rows), "equal": sum(r["equal"] for r in rows),
                                  "max_abs_error": max(r["max_abs_error"] for r in rows)}
            passes = all(x["elements"] == x["equal"] for x in (*gates.values(), *samples.values()))
            if reuse_gate:
                variants = report["variants"]
                assert set(variants) == {"fused", "reuse"}
                assert all(variants["reuse"][k] == report[k] for k in ("activations", "logits"))
                assert variants["reuse"]["pass"] == passes
                extra = [*separate_gates.values(),*variants["fused"]["activations"],*variants["fused"]["logits"]]
                extra_ok = all(x["elements"] == x["equal"] for x in extra)
                assert variants["fused"]["pass"] == extra_ok
                passes = passes and extra_ok
            assert report["pass"] == passes == (report["timing"] is not None)
            if passes and reuse_gate:
                assert set(report["timing"]) == {"separate", "fused", "reuse"}
            policies[policy] = samples | {"passed": passes,
                                         "timings": timing(report["timing"], 15) if passes else None}
        outputs[shape] = {"gate_audit": gate, "policies": policies}
        if preserve_tiny:
            outputs[shape]["scale_audits"] = gates
        hashes[path.stem] = digest(path)
    return {"protocol": protocol, "gpu": prior["gpu"], "checkpoint_sha256": identity,
            "raw_sha256": hashes, "shapes": outputs}


def summarize_packed_topk(work, component_record):
    prior = read(component_record)
    hashes, results, checkpoint = {}, {}, None
    for shape in SHAPES:
        file = work / f"packed-topk-{shape}.json"
        raw = read(file)
        assert (raw["protocol"], raw["shape"], raw["gpu"]) == ("kam-protected-packed-topk-v1", shape, prior["gpu"])
        assert (raw["config_sha256"], raw["fixture_sha256"]) == (prior["selection_sha256"], prior["fixture_sha256"])
        assert checkpoint is None or raw["checkpoint_sha256"] == checkpoint
        checkpoint = raw["checkpoint_sha256"]
        assert raw["max_model_abs_difference"] == 0. and raw["exact_model_values"] == 16
        batch, width = map(int, shape.split("x"))
        audit = raw["audit"]
        cases = {"random": (batch, width), "all_tied": (batch, width),
                 "odd_width": (1, 617 if width == 4096 else 4093), "few_blocks": (1, 103)}
        assert set(audit) == set(cases)
        for name, (b, tokens) in cases.items():
            assert audit[name] == {"route_values": b * 32 * math.ceil(tokens/32) * 8,
                                   "prefill_values": b * tokens * 32 * 128}
        counts = {"means_and_routes": 25, "whole_attention": 25, "full_prefill": 15}
        assert set(raw["timing"]) == set(counts)
        measures = {}
        for step, repeats in counts.items():
            observed = timing(raw["timing"][step], repeats)
            assert set(observed) == {"greedy", "packed"}
            measures[step] = {"timings": observed,
                "wall_median_speedup": 1 - observed["packed"]["wall_p50_ms"] / observed["greedy"]["wall_p50_ms"],
                "cuda_median_speedup": 1 - observed["packed"]["cuda_p50_ms"] / observed["greedy"]["cuda_p50_ms"]}
        results[shape] = {"audit": audit, "config": raw["config"], "exact_model_values": 16, "measurements": measures}
        hashes[file.stem] = digest(file)
    return {"protocol": "kam-protected-packed-topk-v1", "checkpoint_sha256": checkpoint, "gpu": prior["gpu"],
            "raw_sha256": hashes, "shapes": results,
            "full_prefill_practical_gain": results["4x8192"]["measurements"]["full_prefill"]["wall_median_speedup"] >= .01}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "component_summary", "output"):
        cli.add_argument(arg, type=Path)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--fused-swiglu", action="store_true")
    options.add_argument("--preserve-tiny", action="store_true")
    options.add_argument("--reuse-gate", action="store_true")
    options.add_argument("--packed-topk", action="store_true")
    a = cli.parse_args()
    if a.fused_swiglu or a.preserve_tiny or a.reuse_gate:
        result = summarize_fusion(a.work, a.component_summary, preserve_tiny=a.preserve_tiny, reuse_gate=a.reuse_gate)
    elif a.packed_topk:
        result = summarize_packed_topk(a.work, a.component_summary)
    else:
        result = summarize(a.work, a.component_summary)
    write_json(a.output, result)
