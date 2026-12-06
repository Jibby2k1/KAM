"""Retokenize exactly the previous pinned benchmark item IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from prepare import TARGETS, WINDOW, sha_file
from prior_formats import TASKS, assemble, format_row, keys, shared


def read(p):
    return json.loads(p.read_text())


def run(source,prior,out):
    lock=read(out/"BENCHMARK_LOCK.json")
    same=read(out/"ITEM_IDS.json")
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    stamp=read(prior/"tape"/"receipt.json")
    assert stamp["tokenizer_bytes"]==sha_file(prior/"tokenizer.json")
    assert sha_file(prior/"tape"/"train.npz")==stamp["roles"]["train"]["sha256"]
    proposed={}
    failures={}
    for task in TASKS:
        p=source/lock[task]["local"]
        assert sha_file(p)==lock[task]["sha256"]
        rows=([json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            if p.suffix==".jsonl" else pq.ParquetFile(p).read().to_pylist())
        assert len(same[task])==len(set(same[task]))==512
        result=[]
        failures[task]=[]
        for index in same[task]:
            prompt,options,correct=format_row(task,rows[index])
            prompt=prompt.rstrip()
            prefix=tok.encode(prompt,add_special_tokens=False).ids
            candidates=[tok.encode(prompt+" "+choice.lstrip(),add_special_tokens=False).ids for choice in options]
            if (not prefix or len(prefix)>WINDOW-TARGETS
                    or any(x[:len(prefix)]!=prefix or not 0<len(x)-len(prefix)<=TARGETS for x in candidates)):
                failures[task].append(index)
                continue
            result.append((index,correct,len(prefix),[np.asarray(x,dtype="<u2") for x in candidates],
                           [len(c.strip()) for c in options]))
        proposed[task]=result
    bad,audit=shared(proposed,prior/"tape"/"train.npz",prior/"exact_audit")
    receipt={}
    # Mask all padding; the benchmark scorer never reads its token identity.
    import prior_formats
    prior_formats.PADDING=0
    for task,items in proposed.items():
        chosen=[]
        overlap=[]
        for i,gold,prefix,enc,lengths in items:
            if any(not bad.isdisjoint(keys(option)) for option in enc):
                overlap.append(i)
                continue
            for option,candidate in enumerate(enc):
                chosen.append((*assemble(candidate,prefix),i,option,gold,lengths[option]))
        data=dict(zip(("raw","bank","start","count","item","option","gold","length"),zip(*chosen,strict=True),strict=True))
        output=out/f"{task}.npz"
        np.savez(output,**data)
        receipt[task]=dict(items=len(set(data["item"])),candidates=len(chosen),retokenize=failures[task],
                           overlap=overlap,sha256=sha_file(output))
    (out/"receipt.json").write_text(json.dumps(dict(tasks=receipt,exact_audit=audit,
        source_lock=sha_file(out/"BENCHMARK_LOCK.json"),original_items=sha_file(out/"ITEM_IDS.json"),
        train=sha_file(prior/"tape"/"receipt.json")),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","prior","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.source,a.prior,a.out)
