"""Freeze the validation policies, producer receipts and an untouched cohort."""
import argparse
from pathlib import Path

import numpy as np

from prepare import sha_file
from score_address import signature_aux
from score_joint import signature
from auxiliary.summarize import summarize
from train import SEEDS,read,write

MODES=("selection","selection_rating")
OPTIONS=(0.,.5,1.)


def center_policy(root):
    study=root/"centered"
    files={s:study/"dev"/f"{s}.json" for s in SEEDS}
    logs={s:read(p) for s,p in files.items()}
    for seed,log in logs.items():
        assert log["seed"]==seed and log["seal"]==sha_file(root/"SEALED.json")
        assert log["protocol"]==sha_file(study/"PROTOCOL.md")
        assert len(set(log["mean_groups"]))==32 and len(set(log["dev_groups"]))==128
        assert set(log["mean_groups"]).isdisjoint(log["dev_groups"])
    assert len({r["split_sha"] for r in logs.values()})==1
    for key in ("dev_groups","mean_groups"):
        assert len({tuple(x[key]) for x in logs.values()})==1
    center_cost={}
    for kind in MODES:
        center_cost[kind]={}
        for slope in OPTIONS:
            name=f"mean/{kind}/{slope}" if slope else "dot"
            t=np.asarray([[v[:2] for v in x["results"][name].values()] for x in logs.values()])
            assert t.shape==(3,128,2)
            den,num=t.sum((0,1))
            center_cost[kind][str(slope)]=float(num/den)
    per_mode={m:min(OPTIONS,key=lambda s:(center_cost[m][str(s)],s)) for m in MODES}
    best=min(MODES,key=lambda k:(center_cost[k][str(per_mode[k])],per_mode[k],MODES.index(k)))
    return dict(dev={str(s):sha_file(p) for s,p in files.items()}, costs=center_cost, slopes=per_mode,
                primary=best, positive=bool(per_mode[best]), split=logs[SEEDS[0]]["split_sha"])


def lock(root,prior):
    project=root/"next_transfer"
    new=project/"transfer"
    assert signature(root,prior)==read(root/"SEALED.json")
    assert signature_aux(root,prior)==read(root/"auxiliary"/"SEALED.json")
    aux=summarize(root/"auxiliary")
    assert set(aux["panels"])=={"test","book","fr","validation"}
    a=root/"auxiliary"/"opened"
    prepare=read(new/"tape"/"receipt.json")
    bank=new/"bank"/"receipt.json"
    assert read(bank)["tape"]==sha_file(new/"tape"/"receipt.json")
    assert prepare["roster"]==sha_file(new/"SOURCES.tsv")
    assert prepare["protocol"]==sha_file(project/"PROTOCOL.md")
    for role in ("book","fr"):
        assert prepare["roles"][role]["sha256"]==sha_file(new/"tape"/f"{role}.npz")
        assert sha_file(root/"transfer"/"tape"/f"{role}.npz")==prepare["audit"]["earlier"][f"latest_transfer/{role}"]
    return dict(tape=sha_file(new/"tape"/"receipt.json"),bank=sha_file(bank),
        parent=sha_file(root/"SEALED.json"),aux_parent=sha_file(root/"auxiliary"/"SEALED.json"),
        auxiliary=dict(positive=aux["advance"],opened={p.name:sha_file(p) for p in sorted(a.glob("*.json"))}),
        centered=center_policy(root),
        implementation={key:sha_file(project/key) for key in ("PROTOCOL.md","SCORING.md","policy.py","score.py")},
        opened_decision_code=sha_file(root/"auxiliary"/"summarize.py"),
        routing=sha_file(root/"centered"/"routing.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    a=p.parse_args()
    sealed=a.root/"next_transfer"/"SEALED.json"
    assert not sealed.exists()
    write(sealed,lock(a.root,a.prior))
