"""Evaluate unchanged subword checkpoints on the separately locked transfer tape."""
import argparse
from pathlib import Path

import torch

from model import MODES, Model
from prepare import sha_file
from train import SEEDS, assess, inputs, read, vocab_bytes, write

ROLES=("book","fr")
AGE=2048


def freeze(root):
    p=root/"run"/"SEALED.json"
    old=read(p)
    tape=root/"transfer_tape"/"receipt.json"
    bank=root/"transfer_bank"/"receipt.json"
    q=read(tape)
    assert q["original"]==old["tape"] and q["tokenizer"]==old["tokenizer"]
    assert set(q["roles"])==set(ROLES) and all(x["documents"]==8 for x in q["roles"].values())
    assert read(bank)["tape"]==sha_file(tape)
    return dict(prior=sha_file(p),tape=sha_file(tape),bank=sha_file(bank),
                protocol=sha_file(root/"TRANSFER.md"),evaluator=sha_file(Path(__file__)),
                fit=old["fit"],age=AGE)


def run(root,seed,mode,seal):
    d=torch.device("cuda")
    f=root/"run"/f"fit-{seed}-{mode}.json"
    lock=read(seal)
    assert lock==freeze(root) and lock["fit"][f.name]==sha_file(f)
    p=root/"run"/f"{seed}-{mode}-{AGE}.pt"
    assert read(f)["trace"][str(AGE)]["sha256"]==sha_file(p)
    net=Model(mode,seed).to(d)
    net.load_state_dict(torch.load(p,map_location=d,weights_only=True))
    bytes_count=vocab_bytes(root/"tokenizer.json",d)
    metrics={}
    for role in ROLES:
        data=inputs(root/"transfer_tape",root/"transfer_bank",role,d)
        metrics[role]=dict(held=assess(net,data,bytes_count),without_history_term=None)
        if mode=="source":
            before=net.memory.history_weight.detach().clone()
            net.memory.history_weight.data.zero_()
            metrics[role]["without_history_term"]=assess(net,data,bytes_count)
            net.memory.history_weight.data.copy_(before)
    write(root/"run"/f"transfer-{seed}-{mode}.json",dict(seed=seed,mode=mode,parent=sha_file(f),seal=sha_file(seal),roles=metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("seal","test"))
    p.add_argument("root",type=Path)
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    p.add_argument("mode",nargs="?",choices=MODES)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seal=a.root/"run"/"TRANSFER_SEAL.json"
    if a.phase=="seal":
        assert not seal.exists()
        write(seal,freeze(a.root))
    else:
        run(a.root,a.seed,a.mode,seal)
