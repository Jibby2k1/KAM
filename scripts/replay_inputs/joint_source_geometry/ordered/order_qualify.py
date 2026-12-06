"""Freeze all matched fits and audit equal exposure before evaluating opened sources."""
import argparse
import json
from pathlib import Path

from order_train import AGES, BATCH, MODES, SEEDS
from native_tape import TARGETS, sha, write


def read(path):
    return json.loads(path.read_text())


def verify(native, signed, transfer, fresh, root):
    train = native/"tape"/"receipt.json"
    wiki = signed/"tape"/"receipt.json"
    ext = transfer/"tape"/"receipt.json"
    independent = fresh/"tape"/"receipt.json"
    assert read(wiki)["original"]==read(ext)["original"]==read(independent)["original"]==sha(train)
    choices = {}
    facts = {}
    for seed in SEEDS:
        data = {}
        for mode in MODES:
            path = root/"run"/f"fit-{seed}-{mode}.json"
            d=read(path)
            assert (d["seed"],d["mode"],d["tape"])==(seed,mode,sha(train))
            assert set(d["trace"])=={str(x) for x in AGES}
            for age in AGES:
                checkpoint=root/"run"/f"{seed}-{mode}-{age}.pt"
                tr=d["trace"][str(age)]
                assert tr["sha256"]==sha(checkpoint)
                assert tr["targets"]==age*BATCH*TARGETS
            assert d["gpu"] is not None
            data[mode]=d
            choices[path.name]=sha(path)
        assert len({row["order"] for row in data.values()})==1
        assert len({row["initial"] for row in data.values()})==1
        assert len({row["gpu"] for row in data.values()})==1
        assert len({row["parameters"] for row in data.values()})==1
        facts[str(seed)]=dict(device=data["mean"]["gpu"],init=data["mean"]["initial"],order=data["mean"]["order"])
    tests = {"wiki":sha(wiki),"gutenberg":sha(ext),"fedreg":sha(ext),"wikitext":sha(train),
             "fresh_book":sha(independent),"fresh_fr":sha(independent)}
    path=root/"run"/"QUALIFIED.json"
    assert not path.exists()
    write(path,dict(fit=choices,tape=sha(train),tests=tests,facts=facts,protocol=sha(root/"ORDER_PROTOCOL.md"),eval=sha(root/"EVAL.sha256")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for i in ("native","signed","transfer","fresh","root"):
        p.add_argument(i,type=Path)
    a=p.parse_args()
    verify(a.native,a.signed,a.transfer,a.fresh,a.root)
