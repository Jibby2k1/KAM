"""Subword 2×2 checkpoint swap on fixed native and external tapes."""
import argparse
import itertools
from pathlib import Path

import torch

from model import Model
from prepare import sha_file
from train import SEEDS, assess, inputs, read, vocab_bytes, write

AGE=2048
ARMS=("query","source")


def scenario(root,seed,device):
    native=root/"run"/"SEALED.json"
    ext=root/"run"/"TRANSFER_SEAL.json"
    lock=read(native)
    assert read(ext)["prior"]==sha_file(native)
    assert read(ext)["tape"]==sha_file(root/"transfer_tape"/"receipt.json")
    states={}
    for m in ARMS:
        f=root/"run"/f"fit-{seed}-{m}.json"
        assert lock["fit"][f.name]==sha_file(f)
        p=root/"run"/f"{seed}-{m}-{AGE}.pt"
        assert read(f)["trace"][str(AGE)]["sha256"]==sha_file(p)
        states[m]=torch.load(p,map_location=device,weights_only=True)
    diction={}
    for body,head in itertools.product(ARMS,repeat=2):
        model=Model(head,seed).to(device)
        model.load_state_dict({k:v for k,v in states[body].items() if not k.startswith("memory.")}
                              | {k:v for k,v in states[head].items() if k.startswith("memory.")})
        diction[f"{body}:{head}"]=model.eval()
    sizes=vocab_bytes(root/"tokenizer.json",device)
    roles={}
    for key,source,bank,role in (("native",root/"tape",root/"bank","test"),
                                 ("book",root/"transfer_tape",root/"transfer_bank","book"),
                                 ("fr",root/"transfer_tape",root/"transfer_bank","fr")):
        data=inputs(source,bank,role,device)
        rows={k:assess(x,data,sizes) for k,x in diction.items()}
        n,schema=rows["query:query"]["groups"],rows["query:query"]["columns"]
        for v in rows.values():
            assert tuple(v["groups"])==tuple(n) and v["columns"]==schema
        final={}
        p,q=schema.index("nll"),schema.index("body_nll")
        for gid in n:
            a,b,c,d=[rows[k]["groups"][gid] for k in ("query:query","query:source","source:query","source:source")]
            assert a[:2]==b[:2]==c[:2]==d[:2]
            assert a[q]==b[q] and c[q]==d[q]
            final[gid]=[a[0],(a[p]-c[p]+b[p]-d[p])/2,(a[p]-b[p]+c[p]-d[p])/2,
                        (c[p]-d[p])-(a[p]-b[p]),a[q]-c[q],a[p]-d[p]]
        roles[key]=dict(groups=final)
    write(root/"run"/f"cross-{seed}.json",dict(seed=seed,native=sha_file(native),transfer=sha_file(ext),
        columns=["targets","decoder","head","interaction","local_decoder","diagonal"],roles=roles))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scenario(a.root,a.seed,torch.device("cuda"))
