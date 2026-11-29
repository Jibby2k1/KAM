#!/usr/bin/env python3
"""Verify and aggregate the two cached decoder reference-route replays."""
import argparse
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL="kam-decode-reference-route-replay-v1"


def summarize(work):
    base=work/"full-cached-decode-4x8192.json"
    archived=read(base)["results"]["checks"]["protected"]
    hashes,individual={},{}
    sum_keys=("token_checks","matched_tokens","confident_disagreements")
    policies=("real","reference")
    totals={label:{name:0 for name in sum_keys}|{"max_abs_logit_delta":0.,"mean_abs_logit_delta":0.}
            for label in policies}
    paired={key:0 for key in ("fixed_decisions","introduced_disagreements","fixed_confident","introduced_confident")}
    for i in range(2):
        path=work/f"decode-route-replay-{i}.json"
        previous=work/f"decode-layer-attribution-{i}.json"
        raw=read(path)
        assert raw["protocol"]==PROTOCOL and raw["probe_group"]==i and raw["shape"]==[4,8192]
        assert raw["full_decode_sha256"]==digest(base) and raw["attribution_sha256"]==digest(previous)
        hashes[path.stem]=digest(path)
        individual[str(i)]=raw["results"]
        for aligned,start in enumerate(("8128","8139")):
            rows=raw["results"][start]
            frozen=archived[i][aligned]
            assert all(rows["real"][k]==frozen[k] for k in sum_keys)
            assert rows["real"]["token_checks"]==rows["reference"]["token_checks"]
            assert (rows["reference"]["matched_tokens"]-rows["real"]["matched_tokens"]==
                    rows["fixed_decisions"]-rows["introduced_disagreements"])
            assert (rows["real"]["confident_disagreements"]-rows["reference"]["confident_disagreements"]==
                    rows["fixed_confident"]-rows["introduced_confident"])
            for key in paired:
                paired[key]+=rows[key]
            for label in policies:
                row=rows[label]
                target=totals[label]
                for key in sum_keys:
                    target[key]+=row[key]
                target["max_abs_logit_delta"]=max(target["max_abs_logit_delta"],row["max_abs_logit_delta"])
                target["mean_abs_logit_delta"]+=row["mean_abs_logit_delta"]*row["token_checks"]
    for v in totals.values():
        assert v["token_checks"]==952
        v["mean_abs_logit_delta"]/=v["token_checks"]
        v["agreement"]=v["matched_tokens"]/v["token_checks"]
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"totals":totals,"paired":paired,
            "per_group":individual}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
