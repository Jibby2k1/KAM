#!/usr/bin/env python3
"""Move marked evidence while preserving the token multiset and endpoint order."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer, retrieval_segments

PROTOCOL = "kam-evidence-position-v1"
DOMAINS = ("musique","hotpot")
WIDTHS = (4096,8192)
MODES = ("flash","protected","tail-256")
RUNS = tuple((s,a) for s in SEEDS for a in MODES)
PLACEMENTS = ("early","near")
DATA = {"musique":("transfer","retrieval.json"),"hotpot":("hotpot","native.json")}


def read(path):
    return json.loads(path.read_text())


def prepare(root,work):
    tokenizer, tok_path = load_locked_tokenizer(root)

    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False,verbose=False)

    record = {}
    for domain,(prefix,source_name) in DATA.items():
        raw = {r["id"]:r for r in read(work/source_name)["cases"]}
        original_path=work/f"{prefix}-manifest.json"
        source=read(original_path)
        per_width={}
        for width in WIDTHS:
            path=work/f"{prefix}-{width}.json"
            assert digest(path)==source["fixture"][str(width)]["sha256"]
            original=read(path)
            if domain=="musique":
                original=original["retrieval"]
            panels={a:[] for a in PLACEMENTS}
            audit=[]
            for r in original:
                row=raw[r["id"]]
                a,gold,foil=[tokenizer.decode(tokenizer.encode(display(row[key]),truncation=True,
                    max_length=256,add_special_tokens=False)) for key in ("earlier","gold","foil")]
                endpoints=(gold,foil) if r["expected"]==0 else (foil,gold)
                left,right=retrieval_segments(tokenizer,row,a,endpoints)
                first,last=map(encode,(left,right))
                old=r["ids"]
                assert len(old)==width and old[:len(first)]==first and old[-len(last):]==last
                pfx=encode(left.split("\n\nEarlier passage:\n",1)[0])
                bridge=encode("\n\nEarlier evidence passage for answering the question:\n"+a)
                header=encode("\n\nOther candidate passages from the reference collection:\n")
                filler_width=width-len(pfx)-len(bridge)-len(header)-len(last)
                available=old[len(first):len(old)-len(last)]
                assert width//2<=filler_width<=len(available)
                assert literal(row["anchor"],tokenizer.decode(bridge))
                background=header+available[:filler_width]
                early=pfx+bridge+background+last
                near=pfx+background+bridge+last
                assert len(early)==len(near)==width and Counter(early)==Counter(near)
                assert early[:len(pfx)]==near[:len(pfx)]==pfx and early[-len(last):]==near[-len(last):]==last
                for pos, tokens in (("early",early),("near",near)):
                    panels[pos].append({k:r[k] for k in ("id","expected","family")} | {"ids":tokens})
                audit.append({"id":r["id"],"expected":r["expected"],"family":r["family"],
                    "early_span_end":len(pfx)+len(bridge),"near_span_end":width-len(last),"prefix":len(pfx),
                    "endpoint_tail":len(last),"filler_tokens":filler_width})
            assert len(audit)==256
            matrix={}
            for pos,panel in panels.items():
                path=work/f"position-{domain}-{width}-{pos}.json"
                write_json(path,panel)
                matrix[pos]=digest(path)
            per_width[width]={"inputs_sha256":matrix,"placement_audit":audit}
        record[domain]={"source_manifest_sha256":digest(original_path),"by_width":per_width}
    write_json(work/"position-manifest.json",{"protocol":PROTOCOL,"tokenizer_sha256":digest(tok_path),"domains":record})


@torch.inference_mode()
def evaluate(root,source,work,index):
    seed,arm=RUNS[index]
    model,stack,projection,_,checkpoint,attention=load(root,source,work,seed,WindowAttention)
    manifest_path=work/"position-manifest.json"
    manifest=read(manifest_path)
    assert manifest["protocol"]==PROTOCOL
    outcomes={}
    attention.mode=arm
    with attention.installed():
        for domain in DOMAINS:
            outcomes[domain]={}
            for width in WIDTHS:
                outputs={}
                for pos in PLACEMENTS:
                    path=work/f"position-{domain}-{width}-{pos}.json"
                    assert digest(path)==manifest["domains"][domain]["by_width"][str(width)]["inputs_sha256"][pos]
                    outputs[pos]=retrieval_score(model,stack,projection,{"retrieval":read(path)},context=width)
                outcomes[domain][width]=outputs
    write_json(work/f"position-{seed}-{arm}.json",{"protocol":PROTOCOL,"gpu":GPU,"seed":seed,"arm":arm,
        "checkpoint_sha256":checkpoint,"manifest_sha256":digest(manifest_path),"outcomes":outcomes})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        cli.add_argument(name,type=Path)
    cli.add_argument("mode",choices=("prepare","evaluate"))
    cli.add_argument("index",nargs="?",type=int,choices=range(len(RUNS)))
    a=cli.parse_args()
    if a.mode=="prepare":
        prepare(a.root,a.work)
    else:
        evaluate(a.root,a.source,a.work,a.index)
