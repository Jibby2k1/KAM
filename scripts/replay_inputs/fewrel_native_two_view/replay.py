#!/usr/bin/env python3
"""Replay the sealed FewRel two-view comparison with public source pins."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
READER = HERE.parent / "fewrel_native_prefix"
LARGER = HERE.parent / "fewrel_smollm3_role_replication"
REPAIR = READER / "prompt_role_repair"
FROZEN = HERE / "receipts"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def run(script, experiment, *args):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(experiment),env.get("PYTHONPATH")) if x)
    subprocess.run([sys.executable,"-B",str(script),*(str(x) for x in args)],
                   check=True,cwd=script.parent,env=env)


def stage(scratch):
    experiment = scratch / "smollm3_model_preflight"
    reader = scratch / "native_prefix_reader"
    repair = reader / "prompt_role_repair"
    policy = experiment / "two_view_policy"
    repair.mkdir(parents=True)
    policy.mkdir(parents=True)
    folders = ((experiment,LARGER,("replicate.py","reader-protocol.json","model-lock.json")),
               (reader,READER,("native.py","protocol.json")),
               (repair,REPAIR,("repair.py","protocol.json","contexts.json")),
               (policy,HERE,("policy.py","protocol.json","timing.py","timing-protocol.json")))
    for dest,src,files in folders:
        for name in files:
            copyfile(src / name,dest / name)
    return experiment,reader,policy


def original_panels(scratch,experiment,reader,source):
    original = scratch / "original"
    new = scratch / "explicit-v2"
    old = scratch / "explicit-v1"
    run(reader / "native.py",experiment,"prepare","--source",source,"--work",original)
    assert digest(original / "input-lock.json") == digest(READER / "input-lock.json")
    run(LARGER / "replay.py",experiment,"select","--splits",source,"--output",new)
    assert digest(new / "input-seal.json") == digest(REPAIR / "input-seal.json")
    old.mkdir()
    copyfile(FROZEN / "prior-explicit-v1-seal.json",old / "input-seal.json")
    copyfile(new / "blind-natural.json",old / "blind-natural.json")
    assert digest(old / "blind-natural.json") == load(old / "input-seal.json")["case_sha256"]
    return original,old,new


def verify_work(path):
    assert digest(path / "input-seal.json") == digest(FROZEN / "input-seal.json")
    for stage,spec in load(FROZEN / "input-seal.json")["stages"].items():
        assert digest(path / f"blind-{stage}.json") == spec["sha256"]


def main(args):
    work,timing,source = args.work,args.timing,args.source
    if args.phase == "select":
        assert source is not None and timing is not None
        assert not work.exists() and not timing.exists()
    for path in (work,timing):
        if path is not None:
            assert not path.is_relative_to(REPO)
    with TemporaryDirectory(prefix="kam-fewrel-two-view-") as temp:
        scratch = Path(temp)
        experiment,reader,policy = stage(scratch)
        code = policy / "policy.py"
        timing_code = policy / "timing.py"
        if args.phase == "select":
            assert digest(source / "split-manifest.json") == load(FROZEN / "input-seal.json")["source_manifest_sha256"]
            a,b,c = original_panels(scratch,experiment,reader,source)
            common = ("--source",source,"--original",a,"--prior",b,c)
            run(code,experiment,"select","--work",work,*common)
            verify_work(work)
            run(timing_code,experiment,"select","--out",timing,"--main",work,*common)
            assert digest(timing / "input-seal.json") == digest(FROZEN / "timing-input-seal.json")
            print("Both fresh blind selections reproduced their exact public seals.")
            return
        verify_work(work)
        if args.phase in ("score-calibration","score-test"):
            run(code,experiment,args.phase,"--work",work,"--model",args.model)
        elif args.phase == "calibrate":
            run(code,experiment,"calibrate","--work",work)
        elif args.phase == "summary":
            run(code,experiment,"summary","--work",work,"--source",source,
                "--output",work / "aggregate.json")
        else:
            assert timing is not None
            assert digest(timing / "input-seal.json") == digest(FROZEN / "timing-input-seal.json")
            run(timing_code,experiment,"time","--main",work,"--out",timing,
                "--model",args.model,"--result",timing / "aggregate.json")


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("select","score-calibration","calibrate","score-test","summary","time"))
    for name in ("work","source","timing","model"):
        ap.add_argument(f"--{name}",required=name=="work",type=lambda value: Path(value).expanduser().resolve())
    main(ap.parse_args())
