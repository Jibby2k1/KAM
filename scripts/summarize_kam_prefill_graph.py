#!/usr/bin/env python3
"""Summarize exact graph and gate-buffer timings plus retained memory."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-prefill-graph-v1"
SHAPES = ("1x4096","4x4096","1x8192","4x8192")
ACTIVATIONS = ("separate","reuse")
POLICIES = ("tuned","flash")


def summarize(work):
    schedule = work/"sparse-kernel-calibration.json"
    transfer = work/"transfer-manifest.json"
    cell_config = read(schedule)["selected"]
    weight = read(work/"train-731201-protected-evidence.json")["adapter_sha256"]
    results, hashes = {}, {}
    for shape in SHAPES:
        record = work/f"prefill-graph-{shape}.json"
        raw = read(record)
        assert (raw["protocol"],raw["shape"],raw["config"],raw["adapter_sha256"]) == (
            PROTOCOL,shape,cell_config[shape],weight)
        assert raw["fixture_sha256"]==digest(transfer) and raw["config_sha256"]==digest(schedule)
        hashes[record.stem] = digest(record)
        batch = int(shape.split("x")[0])
        body = {}
        for policy in POLICIES:
            data = raw["results"][policy]
            if "fidelity_failure" in data:
                assert data["fidelity_failure"] and "timing" not in data
                body[policy]={"fidelity_failure":data["fidelity_failure"]}
                continue
            assert data["eager_equal_logits_per_activation"] == 16
            assert set(data["capture"]) == set(ACTIVATIONS)
            for artifact in data["capture"].values():
                assert artifact["replay_equal_logits"] == 16+2*batch and artifact["graph_capture_ms"]>0
                assert min(artifact["graph_retained_bytes"].values()) >= 0
            durations = {}
            for mode, timing in data["timing"].items():
                wall, cuda = map(lambda label:np.asarray(timing[label]), ("wall_ms","cuda_ms"))
                assert len(wall)==len(cuda)==25 and min(wall)>0 and min(cuda)>0
                durations[mode] = {"wall_p50_ms":float(np.median(wall)),"wall_p95_ms":float(np.quantile(wall,.95)),
                                   "cuda_p50_ms":float(np.median(cuda)),"incremental_bytes":timing["incremental_allocated_bytes"]}
            assert set(durations) == {f"{label}_{execution}" for label in ACTIVATIONS for execution in ("graph","eager")}
            gain = {label:1-durations[f"{label}_graph"]["wall_p50_ms"]/durations[f"{label}_eager"]["wall_p50_ms"]
                    for label in ACTIVATIONS}
            reuse = {label:1-durations[f"reuse_{label}"]["wall_p50_ms"]/durations[f"separate_{label}"]["wall_p50_ms"]
                     for label in ("graph","eager")}
            body[policy] = {"timing":durations,"capture":data["capture"],"graph_fractional_gain":gain,
                            "reuse_fractional_gain":reuse}
        results[shape] = body
    criteria = {mode:{label:results["4x8192"][mode].get("graph_fractional_gain",{}).get(label,-1.)>=.02
                      for label in ACTIVATIONS} for mode in POLICIES}
    return {"protocol":PROTOCOL,"timing":results,"full_8k_graph_gate":criteria,"raw_sha256":hashes}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
