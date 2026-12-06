"""Seal matched fits, then score the fixed-age subword models."""
import argparse
from pathlib import Path

import torch

from model import MODES, Model
from prepare import TARGETS, sha_file
from train import AGES, BATCH, SEEDS, assess, inputs, read, write, vocab_bytes

FIXED_AGES=(1024,2048)


def provenance(root):
    tape=sha_file(root/"tape"/"receipt.json")
    bank=sha_file(root/"bank"/"receipt.json")
    assert read(root/"bank"/"receipt.json")["tape"]==tape
    old={}
    for seed in SEEDS:
        block={}
        for m in MODES:
            p=root/"run"/f"fit-{seed}-{m}.json"
            q=read(p)
            assert (q["tape"],q["bank"],q["seed"],q["mode"])==(tape,bank,seed,m)
            assert set(q["trace"])=={str(a) for a in AGES}
            for a,x in q["trace"].items():
                checkpoint=root/"run"/f"{seed}-{m}-{a}.pt"
                assert x["sha256"]==sha_file(checkpoint)
                assert x["targets"]==int(a)*BATCH*TARGETS
            block[m]=q
            old[p.name]=sha_file(p)
        assert len({x["order"] for x in block.values()})==1
        assert len({x["initial"] for x in block.values()})==1
        assert len({x["gpu"] for x in block.values()})==1
        assert block["query"]["parameters"]==block["source"]["parameters"]==block["affine"]["parameters"]+1
    return dict(tape=tape,bank=bank,fit=old,ages=FIXED_AGES,
        tokenizer=sha_file(root/"tokenizer.json"),eval=sha_file(root/"HELD_INPUTS.sha256"),
        selection=sha_file(root/"EVALUATION.md"))


def run(root,seed,mode):
    device=torch.device("cuda")
    receipt=root/"run"/"SEALED.json"
    lock=read(receipt)
    assert lock["eval"]==sha_file(root/"HELD_INPUTS.sha256")
    f=root/"run"/f"fit-{seed}-{mode}.json"
    assert sha_file(f)==lock["fit"][f.name]
    q=read(f)
    ds=inputs(root/"tape",root/"bank","test",device)
    bytes_count=vocab_bytes(root/"tokenizer.json",device)
    final={}
    net=Model(mode,seed).to(device)
    for a in FIXED_AGES:
        path=root/"run"/f"{seed}-{mode}-{a}.pt"
        assert sha_file(path)==q["trace"][str(a)]["sha256"]
        net.load_state_dict(torch.load(path,weights_only=True,map_location=device))
        data=assess(net,ds,bytes_count)
        counter=None
        if mode=="source":
            net.memory.history_weight.data.zero_()
            counter=assess(net,ds,bytes_count)
        final[str(a)]=dict(held=data,without_history_term=counter)
    write(root/"run"/f"test-{seed}-{mode}.json",
          dict(seed=seed,mode=mode,parent=sha_file(f),seal=sha_file(receipt),
               gpu=torch.cuda.get_device_name(device),ages=final))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("seal","test"))
    p.add_argument("root",type=Path)
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    p.add_argument("mode",nargs="?",choices=MODES)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if a.phase=="seal":
        path=a.root/"run"/"SEALED.json"
        assert not path.exists()
        write(path,provenance(a.root))
    else:
        run(a.root,a.seed,a.mode)
