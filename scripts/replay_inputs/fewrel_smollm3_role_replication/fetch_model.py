"""Retrieve exactly the pinned, public SmolLM3 checkpoint files into private scratch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
import re
import subprocess


def binary_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def verify(path, info):
    if path.stat().st_size != info["size"]:
        raise ValueError(f"Incomplete checkpoint member {path.name}")
    if info.get("sha256"):
        digest=binary_hash(path)
        assert digest==info["sha256"], f"LFS digest differs for {path.name}"
    else:
        data=path.read_bytes()
        assert sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==info["blobId"]
        digest=sha256(data).hexdigest()
    return {"bytes":info["size"],"sha256":digest}


def run(manifest,target):
    spec=json.loads(manifest.read_bytes())
    assert spec["license"]=="apache-2.0" and spec["model"]=="HuggingFaceTB/SmolLM3-3B"
    assert re.fullmatch(r"[a-f0-9]{40}",spec["commit"])
    # Small companion files and both original BF16 shards. No generated or user data is sent.
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    def fetch(item):
        name,info=item
        assert re.fullmatch(r"[A-Za-z0-9._\-]+",name) and name not in {".",".."}
        path=target/name
        if path.is_file():
            return name,verify(path,info)
        temp=target/(name+".incomplete")
        url=f"https://huggingface.co/{spec['model']}/resolve/{spec['commit']}/{name}"
        args=["curl","--fail","--silent","--show-error","--location","--proto","=https",
              "--proto-redir","=https","--max-time","1200","--connect-timeout","10",
              "--max-filesize",str(info["size"] + 1024*1024),"--output",str(temp)]
        if temp.exists() and temp.stat().st_size < info["size"]:
            args.extend(["--continue-at","-"])
        if not temp.exists() or temp.stat().st_size != info["size"]:
            subprocess.run(args+[url],check=True)
        measured=verify(temp,info)
        temp.rename(path)
        print("Verified",name,measured["bytes"],flush=True)
        return name,measured
    files=sorted(spec["files"].items(),key=lambda item:item[1]["size"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts=dict(pool.map(fetch, files))
    commit={"model":spec["model"],"commit":spec["commit"],"asset_lock_sha256":binary_hash(manifest),
            "original_safetensor_shards_verified":2,"assets":receipts}
    file=target.parent/"verified-assets.json"
    file.write_text(json.dumps(commit,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    args=parser.parse_args()
    run(args.manifest,args.model)
