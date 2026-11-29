#!/usr/bin/env python3
"""Replay the cache-level protected decode fidelity and timing gate."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL="kam-cached-protected-decode-v1"
SHAPES=((1,4096),(4,4096),(1,8192),(4,8192))


def summarize(work,scripts):
    manifest=work/"transfer-manifest.json"
    fit=read(work/"train-731201-protected-evidence.json")
    hashes,results={},{}
    for batch,width in SHAPES:
        shape=f"{batch}x{width}"
        path=work/f"cached-decode-{shape}.json"
        raw=read(path)
        assert (raw["protocol"],raw["seed"],raw["objective"],raw["shape"],raw["layer"])==(
            PROTOCOL,SEEDS[0],"evidence",[batch,width],24)
        assert raw["fixture_sha256"]==digest(manifest)
        assert raw["adapter_sha256"]==fit["adapter_sha256"]
        for tag,file in (("prefill","kam_backbone_block_attention.py"),("cached","kam_cached_protected_decode.py")):
            assert raw[f"{tag}_source_sha256"]==digest(scripts/file)
        record=raw["results"]
        assert set(record["parity"])=={"random","tied","model_layer"}
        totals={name:0 for name in ("outputs","routes")}
        exact=True
        for group in record["parity"].values():
            assert [test["start"] for test in group]==[width-64,width-53]
            for row in group:
                for kind,elements in (("outputs",32*128),("routes",32*8)):
                    measure=row[kind]
                    assert measure["tested"]==(width-row["start"])*batch*elements
                    totals[kind]+=measure["tested"]
                    exact &= measure["changed"]==0 and measure["max_abs_delta"]==0
        assert exact==record["passed"]
        values={"exact":exact,"checked_counts":totals}
        if exact:
            assert record["trace_steps"]==64
            assert set(record["timing"])=={"flash","protected","initialize_complete_means"}
            timings={}
            for name,data in record["timing"].items():
                assert all(len(data[key])==17 and min(data[key])>0 for key in ("wall_ms","cuda_ms"))
                timings[name]={key:np.quantile(data[key], [.5,.95]).tolist() for key in ("wall_ms","cuda_ms")} | {
                    "incremental_allocated_bytes":data["incremental_allocated_bytes"]}
            values |= {"timing":timings,
                "proxy_route_output_extra_bytes":record["proxy_route_output_extra_bytes"],
                "cache_kv_bytes":record["cache_kv_bytes"],
                "wall_p50_speed_gain":1-timings["protected"]["wall_ms"][0]/timings["flash"]["wall_ms"][0]}
        else:
            assert "timing" not in record
        results[shape]=values
        hashes[path.stem]=digest(path)
    main=results["4x8192"]
    return {"protocol":PROTOCOL,"results":results,"raw_sha256":hashes,
            "performance_gate":bool(main["exact"] and main["wall_p50_speed_gain"]>=.05)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work,Path(__file__).resolve().parent))
