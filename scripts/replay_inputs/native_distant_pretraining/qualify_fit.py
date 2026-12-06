"""Verify completed paired fits, intervention parity and holdout seal."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_tape import sha, write

SEEDS = (710831,710839,710857)
MODES = ("short","wide","local","fixed","affine","product")
AGES = (0,32,256,1024)
TOL = 2e-6


def read(p):
    return json.loads(p.read_text())


def qualify(tape, run):
    tape_sha=sha(tape/"receipt.json")
    receipt=read(tape/"receipt.json")
    assert not list(run.glob("test-*.json"))
    assert receipt["roles"]["test"]["targets"]>=8192 and receipt["roles"]["test"]["articles"]>=24
    fits={}
    qualified=[]
    for seed in SEEDS:
        body, order, params, initial, examples = set(),set(),{}, {},set()
        for mode in MODES:
            name=f"fit-{seed}-{mode}.json"
            info=read(run/name)
            assert info["seed"]==seed and info["mode"]==mode and info["tape"]==tape_sha
            body.add(info["initial"])
            order.add(info["order"])
            params[mode]=info["parameters"]
            assert set(info["trace"])=={str(a) for a in AGES}
            for age in AGES:
                row=info["trace"][str(age)]
                assert sha(run/f"{seed}-{mode}-{age}.pt")==row["sha256"]
                assert row["targets"]==age*1024
                assert np.isfinite(row["dev"]["nll"])
                assert row["dev"]["max_sham"]<=TOL and row["dev"]["max_restore"]<=TOL
                groups=np.stack(list(row["dev"]["groups"].values())).sum(axis=0)
                assert groups[0,0]==receipt["roles"]["validation"]["targets"]
                assert groups[7,0]>=512
                examples.add(int(groups[7,0]))
                if age==0 and mode in ("fixed","affine","product"):
                    initial[mode]=row["dev"]["nll"]
            fits[name]=sha(run/name)
        assert len(body)==len(order)==len(examples)==1
        assert abs(initial["product"]-initial["fixed"])<=TOL
        assert abs(initial["affine"]-initial["fixed"])<=TOL
        assert params["short"]==params["wide"]==params["local"]==params["fixed"]
        assert params["affine"]==params["product"]==params["short"]+10
        qualified.append(dict(seed=seed,parameters=params,paired_edit_targets=examples.pop()))
    write(run/"QUALIFIED.json",dict(tape=tape_sha,fit=fits,qualification=qualified,
                                        fit_source=sha(Path(__file__).with_name("TRAIN.sha256")),
                                        score_source=sha(Path(__file__).with_name("SCORE.sha256"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    qualify(a.tape,a.run)
