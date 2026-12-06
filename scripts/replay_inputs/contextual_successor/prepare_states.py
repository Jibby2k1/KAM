"""Recover causal landmark inputs for the conditional successor study."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from probe import PANELS, histories, numpy_data, sha, sources

WIDTH = 32
SUFFIX = 6


def layout(tape, texts):
    targets = tape["windows"][:,65:]
    depth = tape["depth"][:,:-1]
    first, second = (tape[key][:,:-1] for key in ("value","second"))
    available = (depth>0) & (first==targets[:,:-1,None])
    same = (second[...,None] == second[...,None,:]) & available[...,None,:]
    ambiguous = available.sum(-1) > (same & available[..., :,None]).sum(-1).max(-1)
    row, step = np.where(ambiguous)
    candidate = available[row,step]
    groups = tape["groups"][row]
    queries = np.full((len(row), WIDTH), -1, dtype=np.int32)
    keys = np.full((*candidate.shape, WIDTH), -1, dtype=np.int32)
    for group in sorted(set(groups)):
        ids = texts[group]
        book_rows = np.flatnonzero(tape["groups"]==group)
        mapping = {ids[i:i+129].astype(np.uint16).tobytes(): i for i in range(0,len(ids)-128,64)}
        offsets = {r:mapping[tape["windows"][r].astype(np.uint16).tobytes()] for r in book_rows}
        picks = np.flatnonzero(groups==group)
        positions = np.asarray([offsets[row[i]] for i in picks]) + 65 + step[picks]
        queries[picks] = histories(ids,positions,WIDTH)
        sub, col = np.where(candidate[picks])
        choice = picks[sub]
        age = tape["age"][row[choice],step[choice],col].astype(np.int64)
        old = positions[sub]-age
        if np.any(old+1>=positions[sub]):
            raise ValueError("stored continuation crosses its query")
        np.testing.assert_array_equal(ids[old], first[row[choice],step[choice],col])
        np.testing.assert_array_equal(ids[old+1], second[row[choice],step[choice],col])
        keys[choice,col] = histories(ids,old,WIDTH)
        verify = min(SUFFIX,4)
        matched = np.cumprod((keys[choice,col,-verify:] == queries[choice,-verify:])[:,::-1],axis=1).sum(1)
        assert np.all(matched>=depth[row[choice],step[choice],col])
    assert np.all(queries[:,-1]>=0) and np.all(keys[candidate,-1]>=0)
    sham = keys.copy()
    replaced = np.zeros_like(candidate)
    for i, mask in enumerate(candidate):
        usable = np.flatnonzero(mask & (keys[i,:,0]>=0))
        if len(usable) >= 2:
            sham[i,usable,:-SUFFIX] = keys[i,np.roll(usable,1),:-SUFFIX]
            replaced[i,usable] = np.any(sham[i,usable,:-SUFFIX]!=keys[i,usable,:-SUFFIX],axis=1)
    np.testing.assert_array_equal(sham[..., -SUFFIX:], keys[..., -SUFFIX:])
    stack = np.concatenate([queries,keys[candidate],sham[candidate]])
    unique, inverse = np.unique(stack,axis=0,return_inverse=True)
    n = len(queries)
    k = int(candidate.sum())
    return dict(window=unique, query=inverse[:n], keys=inverse[n:n+k], sham=inverse[n+k:],
                candidate=candidate, row=row, step=step+1, source_groups=groups, replaced=replaced)


def prepare(parent, run):
    prior = parent/"common-pretrained-identity"
    joint = parent/"retained-joint"
    held = json.loads((prior/"held-source.json").read_text())
    dev = json.loads((joint/"fit-source.json").read_text())
    model = parent/"subword-occurrence-write/model"
    tok = model/"tokenizer.json"
    assert sha(tok)=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tokenizer = Tokenizer.from_file(str(tok))
    report = {"protocol":sha(run/"PROTOCOL.md"),"prepare_code":sha(Path(__file__)), "domains":{}}
    for name in PANELS:
        rc = dev if name=="dev" else held
        path = (joint if name=="dev" else prior)/f"{name}.npz"
        old = numpy_data(path,rc["domains"][name]["sha256"])
        arrays = layout(old,sources(parent,name,tokenizer,held))
        out = run/f"landmarks-{name}.npz"
        np.savez_compressed(out,**arrays)
        report["domains"][name] = {"input_sha256":sha(path),"sha256":sha(out),
                                    "ambiguous":len(arrays["row"]),"unique_prefixes":len(arrays["window"]),
                                    "compatible_records":int(arrays["candidate"].sum()),
                                    "changed_sham_keys":int(arrays["replaced"].sum())}
    (run/"landmark-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    prepare(args.prior_root,args.out)
