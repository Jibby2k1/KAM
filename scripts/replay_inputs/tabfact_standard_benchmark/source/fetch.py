"""Fetch only preregistered original TabFact blobs to private local scratch."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1,sha256
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen

BASE=Path(__file__).resolve().parent
ROUTE=BASE/"route-private.json"
route=json.loads(ROUTE.read_bytes())
root=BASE/"author-data-private"
assert sha256((BASE/"PROTOCOL.md").read_bytes()).hexdigest()==route["protocol_sha256"]
assert len(route["files"])<=305 and route["source_byte_count"]<=40*1024**2
assert sum(x["bytes"] for x in route["files"].values())==route["source_byte_count"]
root.mkdir(mode=0o700)


def fetch(item):
    name,meta=item
    size=meta["bytes"]
    assert not name.startswith(("challenge/","..","/")) and ".." not in Path(name).parts
    url=f"https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/{route['commit']}/{quote(name,safe='/')}"
    r=Request(url,headers={"User-Agent":"KAM TableFact source qualification (https://github.com/Jibby2k1/KAM)"})
    with urlopen(r,timeout=20) as response:
        assert response.geturl()==url
        data=response.read(size+1)
    assert len(data)==size,"Declared official blob size differs"
    ref=sha1(f"blob {size}\0".encode()+data).hexdigest()
    assert ref==meta["git_blob"],"Declared official Git blob differs"
    dst=root/name
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open("xb") as fp:
        fp.write(data)
    return {"bytes":size,"sha256":sha256(data).hexdigest(),"git_blob":ref}


items=list(route["files"].items())
pins={}
with ThreadPoolExecutor(max_workers=6) as workers:
    for lo in range(0,len(items),12):
        chunk=items[lo:lo+12]
        pins.update((k,result) for ((k,_),result) in zip(chunk,workers.map(fetch,chunk),strict=True))
        if len(pins)%60==0:
            print("Verified blob count",len(pins),flush=True)
verify={"commit":route["commit"],"route_sha256":sha256(ROUTE.read_bytes()).hexdigest(),
        "source_byte_count":sum(x["bytes"] for x in pins.values()),"downloaded_count":len(pins),"files":pins}
with (root/"verified-blobs-private.json").open("x") as fp:
    json.dump(verify,fp,sort_keys=True,indent=2);fp.write("\n")
print("Verified all authorized blob sizes and Git identities.",flush=True)
