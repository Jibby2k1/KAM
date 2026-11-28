#!/usr/bin/env python3
"""Replay traced CUDA component shares and independent prefill latency."""
import argparse
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from summarize_kam_causal_proxy_tiles import timing
from summarize_kam_evidence_pins import archive

PROTOCOL="kam-prefill-component-v1"
SHAPES=("1x4096","4x4096","1x8192","4x8192")


def read(path):
    return json.loads(path.read_text())


def summarize(work, setup_path, fixture_path, prior_path):
    setup=read(setup_path)
    hashes, results={},{}
    original=json.loads(archive(prior_path)[f"transfer-{SEEDS[0]}-flash"])
    for shape in SHAPES:
        path=work/f"component-{shape}.json"
        row=read(path)
        hashes[path.stem]=digest(path)
        props=("protocol","gpu","seed","checkpoint_sha256","fixture_sha256","selection_sha256","shape","kernel_config")
        assert tuple(row[k] for k in props)==(PROTOCOL,setup["gpu"],SEEDS[0],original["checkpoint_sha256"],
                digest(fixture_path),digest(setup_path),shape,setup["selected"][shape])
        profiles={}
        assert set(row["components"])==set(row["untraced_profile"])
        for arm,trials in row["components"].items():
            assert len(trials)==3
            complete=np.array([x["cuda_activity_ms"] for x in trials])
            assert np.isfinite(complete).all() and min(complete)>0
            measurements={k:[] for k in ("native_attention_kernel","attention_projections_and_rotary",
                                         "feed_forward","live_adapter","remaining")}
            for trial in trials:
                groups=trial["named_scopes"]
                times=(groups["backbone_attention_kernel"],trial["attention_projections_ms"],groups["feed_forward"],
                       groups["live_adapter"],trial["unassigned_ms"])
                assert abs(sum(times)-trial["cuda_activity_ms"])<1e-6
                assert trial["cuda_events"]>0 and all(x>0 for x in times[:4])
                for name,value in zip(measurements,times,strict=True):
                    measurements[name].append(value)
            profiles[arm]={"cuda_activity_p50_ms":float(np.median(complete)),"components":{
                name:{"p50_ms":float(np.median(v)),"median_share":float(np.median(np.asarray(v)/complete))}
                for name,v in measurements.items()}}
        results[shape]={"trace":profiles,"untraced":timing(row["untraced_profile"],15)}
    return {"protocol":PROTOCOL,"gpu":setup["gpu"],"raw_sha256":hashes,"shapes":results,
            "fixture_sha256":digest(fixture_path),"selection_sha256":digest(setup_path)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","setup","fixture","prior","output"):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    write_json(a.output,summarize(a.work,a.setup,a.fixture,a.prior))
