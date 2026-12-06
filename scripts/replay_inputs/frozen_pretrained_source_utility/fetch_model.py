"""Acquire only pinned public weights, config, and tokenizer."""
import argparse
import json
from pathlib import Path

from acquire import acquire, hash_file


def run(root):
    lock=json.loads((root/"CHECKPOINT_LOCK.json").read_text())
    out=root/"checkpoint"
    out.mkdir(exist_ok=True,mode=0o700)
    base=f"https://huggingface.co/{lock['name']}/resolve/{lock['revision']}"
    hashes={}
    for name,info in lock["files"].items():
        p=out/name
        git="git" in info
        acquire(f"{base}/{name}",p,info["bytes"],info["git"] if git else info["sha256"],git)
        hashes[name]=hash_file(p)
    print(json.dumps({"checkpoint":lock["name"],"revision":lock["revision"],"files":hashes},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
