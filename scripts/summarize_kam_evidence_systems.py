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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "component_summary", "output"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    write_json(a.output, summarize(a.work, a.component_summary))
