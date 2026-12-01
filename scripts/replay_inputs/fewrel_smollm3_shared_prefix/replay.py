"""Replay the exact fourth-view prefix study using the published dependency sources."""
import argparse
import importlib.util
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"fewrel_native_two_view"
OLD=HERE.parent/"fewrel_native_prefix_lowcopy"
PANEL=HERE.parent/"fewrel_native_prefix_warm_panel"


def load_upstream():
    spec=importlib.util.spec_from_file_location("two_view_replay",PARENT/"replay.py")
    upstream=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    return upstream


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("select","fixture","time"))
    for name in ("work","reserved","deps","model"):
        p.add_argument(f"--{name}",type=lambda x:Path(x).expanduser().resolve(),
                       required=name in ("work","deps"))
    a=p.parse_args()
    assert not a.work.is_relative_to(HERE.parents[2])
    replay=load_upstream()
    with TemporaryDirectory(prefix="kam-smollm3-prefix-") as tmp:
        root=Path(tmp)
        experiment,_,_=replay.stage(root)
        old=root/"native_prefix_lowcopy"
        old.mkdir()
        copyfile(OLD/"lowcopy.py",old/"lowcopy.py")
        panel=root/"native_prefix_timing_panel"
        panel.mkdir()
        copyfile(PANEL/"panel.py",panel/"panel.py")
        study=experiment/"shared_prefix_v1"
        study.mkdir()
        for name in ("protocol.json","share.py"):
            copyfile(HERE/name,study/name)
        cmd=[a.phase,"--work",a.work,"--deps",a.deps]
        if a.phase=="select":
            assert a.reserved is not None
            cmd += ["--reserved",a.reserved]
        else:
            assert a.model is not None
            cmd += ["--model",a.model]
        replay.run(study/"share.py",experiment,*cmd)
        if a.phase=="select":
            expected=HERE/"receipts"/"input-seal.json"
            assert (a.work/"input-seal.json").read_bytes()==expected.read_bytes()
            print("Reproduced the exact 18-pair natural selection and runtime seal.")


if __name__=="__main__":
    main()
