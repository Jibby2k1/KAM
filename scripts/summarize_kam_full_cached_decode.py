#!/usr/bin/env python3
"""Compare qualified full-reader cached traces at matched shapes."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL="kam-full-cached-protected-decode-v1"
SHAPES=((1,4096),(4,4096),(1,8192),(4,8192))
POLICIES=("flash","protected")


def summarize(work,scripts):
    manifest=work/"transfer-manifest.json"
    weights=read(work/"train-731201-protected-evidence.json")
    results,hashes={},{}
    for batch,width in SHAPES:
        shape=f"{batch}x{width}"
        path=work/f"full-cached-decode-{shape}.json"
        raw=read(path)
        assert (raw["protocol"],raw["seed"],raw["shape"],raw["steps"],raw["confidence_threshold"])==(
            PROTOCOL,SEEDS[0],[batch,width],64,.25)
        assert raw["adapter_sha256"]==weights["adapter_sha256"] and raw["fixture_sha256"]==digest(manifest)
        for key,file in (("benchmark","benchmark_kam_full_cached_decode.py"),("cache","kam_cached_protected_decode.py")):
            assert raw[f"{key}_source_sha256"]==digest(scripts/file)
        result=raw["results"]
        assert set(result["checks"])==set(POLICIES)
        decisions={}
        for mode,groups in result["checks"].items():
            assert len(groups)==8//batch
            for starts in groups:
                assert [r["initial"] for r in starts]==[width-64,width-53]
                assert [r["token_checks"] for r in starts]==[batch*65,batch*54]
            flat=[item for g in groups for item in g]
            counts={key:sum(x[key] for x in flat) for key in (
                "token_checks","matched_tokens","confident_tokens","confident_disagreements")}
            assert 0<=counts["matched_tokens"]<=counts["token_checks"]==952
            agree=counts["matched_tokens"]/counts["token_checks"]
            passed=agree>=.99 and counts["confident_disagreements"]==0
            assert result["decisions"][mode]=={"agreement":agree,"passed":passed}
            decisions[mode]=counts | {"agreement":agree,"passed":passed,
                "max_abs_logit_delta":max(x["max_abs_logit_delta"] for x in flat),
                "mean_abs_logit_delta":sum(x["mean_abs_logit_delta"]*x["token_checks"] for x in flat)/952}
        current={"decisions":decisions}
        if all(r["passed"] for r in decisions.values()):
            table={}
            for name,cell in result["timing"].items():
                assert all(len(cell[key])==9 and min(cell[key])>0 for key in ("wall_ms","cuda_ms"))
                table[name]={k:np.quantile(cell[k],[.5,.95]).tolist() for k in ("wall_ms","cuda_ms")} | {
                    "incremental_allocated_bytes":cell["incremental_allocated_bytes"]}
            assert set(table)=={f"{p}/{s}" for p in POLICIES for s in ("prefill","decode","request")}
            resident=result["resident_cache"]
            assert resident["protected"]["backbone_kv"]==resident["flash"]["backbone_kv"]
            assert resident["protected"]["adapter_kv"]==resident["flash"]["adapter_kv"]
            current |= {"timings":table,"resident_cache":resident,
                "wall_p50_gain":{s:1-table[f"protected/{s}"]["wall_ms"][0]/table[f"flash/{s}"]["wall_ms"][0]
                                 for s in ("prefill","decode","request")}}
        else:
            assert "timing" not in result
        results[shape]=current
        hashes[path.stem]=digest(path)
    main=results["4x8192"].get("wall_p50_gain")
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"results":results,
            "integrated_gate":main is not None and main["decode"]>=.03}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work,Path(__file__).resolve().parent))
