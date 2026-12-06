"""Retokenize the exact locked classic item IDs and screen against the adaptation tape."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import bench_prepare as source
from commission_stronger import read, sha


def run(root, frozen_bench, old_bench, adaptation):
    verified = read(root/"CHECKPOINT_VERIFIED.json")
    config = read(root/"checkpoint"/"config.json")
    tokenizer = root/"checkpoint"/"tokenizer.json"
    assert sha(tokenizer) == verified["files"]["tokenizer.json"]
    tok = Tokenizer.from_file(str(tokenizer))
    source.PADDING = int(config["eos_token_id"])
    assert 0 <= source.PADDING < config["vocab_size"]
    basis = frozen_bench/"receipt.json"
    original = read(basis)
    seal = frozen_bench/"SEALED.json"
    assert read(seal)["bench"] == sha(basis)
    assert original["source_bench"] == sha(old_bench/"receipt.json")
    locked = read(old_bench/"BENCHMARK_LOCK.json")
    stamp = read(adaptation/"tape"/"receipt.json")
    assert stamp["tokenizer_bytes"]==sha(tokenizer)
    train = adaptation/"tape"/"train.npz"
    assert sha(train)==stamp["roles"]["train"]["sha256"]
    packets, dropped = {}, {}
    for task in source.TASKS:
        info = locked[task]
        raw = old_bench/"source"/info["local"]
        assert sha(raw)==info["sha256"]
        rows = ([json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
                if raw.suffix==".jsonl" else pq.ParquetFile(raw).read().to_pylist())
        selected = original["tasks"][task]["retained"]
        assert len(selected)==512
        packets[task], dropped[task] = [], []
        for i in selected:
            prompt, opts, gold = source.format_row(task,rows[i])
            prefix = tok.encode(prompt.rstrip(),add_special_tokens=False).ids
            enc = [tok.encode(prompt.rstrip()+" "+c.lstrip(),add_special_tokens=False).ids for c in opts]
            if not 0<len(prefix)<=source.WINDOW-source.TARGETS or any(
                v[:len(prefix)]!=prefix or not 0<len(v)-len(prefix)<=source.TARGETS for v in enc):
                dropped[task].append(i)
                continue
            assert all(0<=j<config["vocab_size"] for v in enc for j in v)
            packets[task].append((i,gold,len(prefix),[np.asarray(v,dtype="<u2") for v in enc],
                                  [len(c.strip()) for c in opts]))
    blocked, audit = source.shared(packets,train,adaptation/"exact_audit")
    dest = root/"classic_inputs"
    dest.mkdir(exist_ok=False)
    tasks = {}
    for task, inputs in packets.items():
        retained, removed, no_long = [], [], []
        arrays = [[] for _ in range(8)]
        for i,gold,prefix,enc,chars in inputs:
            if any(not blocked.isdisjoint(source.keys(v)) for v in enc):
                removed.append(i)
                continue
            if not any(len(v)>=source.KEY for v in enc):
                no_long.append(i)
            retained.append(i)
            for j,v in enumerate(enc):
                for column,value in zip(arrays,(*source.assemble(v,prefix),i,j,gold,chars[j]),strict=True):
                    column.append(value)
        assert len(retained)+len(removed)+len(dropped[task])==512
        out = dest/f"{task}.npz"
        names = ("raw","bank","start","count","item","option","gold","length")
        np.savez(out,**dict(zip(names,arrays,strict=True)))
        tasks[task] = dict(sha256=sha(out),retained=retained,exact_overlap=removed,
                           incompatible_token_boundary=dropped[task],no_32_token_string=no_long)
    (dest/"receipt.json").write_text(json.dumps(dict(
        model=sha(root/"CHECKPOINT_VERIFIED.json"),old_benchmark=sha(seal),train=sha(train),
        tokenizer=sha(tokenizer),source_lock=sha(old_bench/"BENCHMARK_LOCK.json"),
        audit=audit,tasks=tasks),sort_keys=True,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("frozen_bench",type=Path)
    p.add_argument("old_bench",type=Path)
    p.add_argument("adaptation",type=Path)
    a=p.parse_args()
    run(a.root,a.frozen_bench,a.old_bench,a.adaptation)
