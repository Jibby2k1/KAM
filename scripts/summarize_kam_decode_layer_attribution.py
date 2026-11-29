#!/usr/bin/env python3
"""Summarize matched layer traces from the cache fidelity attribution."""
import argparse
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-decode-layer-attribution-v1"
METRICS = ("q","k","v","attention","fixed_qkv_attention")


def summarize(work):
    summary={"protocol":PROTOCOL,"raw_sha256":{},"results":{}}
    parent = work/"full-cached-decode-4x8192.json"
    for group in range(2):
        path=work/f"decode-layer-attribution-{group}.json"
        raw=read(path)
        assert raw["protocol"]==PROTOCOL and raw["probe_group"]==group
        assert raw["positions"]==[8128,8192] and raw["parent_result_sha256"]==digest(parent)
        summary["raw_sha256"][path.stem] = digest(path)
        summary["results"][str(group)]={}
        for mode,value in raw["results"].items():
            layers=value["layers"]
            order=[layers[str(i)] for i in range(32)]
            rows=[]
            for row in order:
                assert all(len(row[key])==64 for key in METRICS)
                assert all(len(row[key])==(2 if mode=="protected" else 0)
                           for key in ("routes","fixed_qkv_routes"))
                rows.append({
                    "changed_elements":{k:sum(int(t[0]) for t in row[k]) for k in METRICS},
                    "max_abs":{k:max(t[1] for t in row[k]) for k in METRICS},
                    "changed_ordered_routes":sum(int(t[0]) for t in row["routes"]),
                    "changed_route_memberships":sum(int(t[1]) for t in row["routes"]),
                    "fixed_qkv_changed_route_memberships":sum(int(t[1]) for t in row["fixed_qkv_routes"]),
                })
            summary["results"][str(group)][mode]={
                "vocabulary":value["vocabulary"],"layer_stats":rows,
                "protected_route_count":32*2*4*32 if mode=="protected" else None,
                "memberships_changed":sum(x["changed_route_memberships"] for x in rows),
                "fixed_qkv_attention_changed":sum(x["changed_elements"]["fixed_qkv_attention"] for x in rows),
            }
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
