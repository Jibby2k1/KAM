"""Capture pinned OpenStax CNXML and verify every returned Git blob."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen, Request


def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def capture(root,repo,revision,item):
    name=item["path"]
    dst=root/"raw"/repo/name
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file() and blob(dst.read_bytes())==item["sha"]:
        return dst.stat().st_size
    url=f"https://raw.githubusercontent.com/openstax/{repo}/{revision}/{quote(name)}"
    for attempt in range(3):
        try:
            request=Request(url,headers={"User-Agent":"KAM-research-replay/1"})
            with urlopen(request,timeout=16) as f:
                raw=f.read()
            if len(raw)!=item["size"] or blob(raw)!=item["sha"]:
                raise ValueError(f"unexpected Git blob for {repo}/{name}")
            dst.write_bytes(raw)
            return len(raw)
        except (OSError,ValueError):
            if attempt==2:
                raise
            time.sleep(0.4*(attempt+1))
    raise RuntimeError("unreachable")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    inventory={}
    with ThreadPoolExecutor(max_workers=14) as pool:
        for file in sorted(a.root.glob("osbooks-*.json")):
            tree=json.loads(file.read_text())
            repo=file.stem
            revision=(a.root/f"{repo}.sha").read_text().strip()
            if revision!=tree["sha"] or tree.get("truncated"):
                raise ValueError(f"incomplete pinned tree {repo}")
            items=[x for x in tree["tree"] if x["type"]=="blob" and
                   (x["path"].endswith(("index.cnxml",".collection.xml"))
                    or x["path"] in ("LICENSE","LICENSE.md","README.md"))]
            results=[pool.submit(capture,a.root,repo,revision,x) for x in items]
            inventory[repo]={"revision":revision,"files":len(items),
                             "verified_git_blob_bytes":sum(x.result() for x in results)}
    (a.root/"capture-receipt.json").write_text(json.dumps(inventory,indent=2,sort_keys=True)+"\n")
