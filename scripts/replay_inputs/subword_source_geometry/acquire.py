"""Acquire pinned public inputs without logging access tokens or text."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def hash_file(path,algorithm="sha256",git_blob=False):
    h=hashlib.new(algorithm)
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**21),b""):
            h.update(b)
    return h.hexdigest()


def acquire(url,out,n,digest,git=False):
    temp=out.with_suffix(out.suffix+".part")
    if not out.exists():
        if not temp.exists() or temp.stat().st_size<n:
            subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","3",
                "--connect-timeout","15","--max-time","420","--continue-at","-","-o",str(temp), url],check=True)
        assert temp.stat().st_size==n, (temp,temp.stat().st_size,n)
        assert hash_file(temp,"sha1" if git else "sha256",git)==digest
        temp.replace(out)
        return
    assert out.stat().st_size==n
    assert hash_file(out,"sha1" if git else "sha256",git)==digest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    r=a.root
    lock=json.loads((r/"SOURCE_LOCK.json").read_text())
    base="https://huggingface.co"
    acquire(f"{base}/{lock['tokenizer']}/resolve/{lock['tokenizer_revision']}/{lock['tokenizer_path']}",
            r/"tokenizer.json",lock["tokenizer_bytes"],lock["tokenizer_git_blob"],True)
    acquire(f"{base}/datasets/{lock['dataset']}/resolve/{lock['revision']}/{lock['shard']}",
            r/"corpus.parquet",lock["bytes"],lock["sha256"])
    print(json.dumps({"revision":lock["revision"],"sha256":lock["sha256"],
                      "tokenizer_revision":lock["tokenizer_revision"],"status":"checksum verified"}))
