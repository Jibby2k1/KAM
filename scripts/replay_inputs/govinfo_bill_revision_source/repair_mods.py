"""Recover the original fixed MODS roster that omitted an XML declaration."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from metadata import HOST, ORIGIN, sha

OLD_RECEIPT="c1694d587dbb093ed4588ea75fabfa5d075a0da6259f7db5e23d23e8dba1e6e5"
MAX=45*2**20


def recover(edition):
    url=f"{ORIGIN}/metadata/pkg/{edition}/mods.xml"
    request=Request(url,headers={"User-Agent":"KAM research reproducibility source audit"})
    with urlopen(request,timeout=35) as upstream:
        final=urlparse(upstream.url)
        assert upstream.status==200 and final.scheme=="https" and final.hostname==HOST
        raw=upstream.read(2**20+1)
    assert len(raw)<=2**20 and ET.fromstring(raw).tag=="{http://www.loc.gov/mods/v3}mods"
    return {"edition":edition,"kind":"mods","url":url,"bytes":len(raw),"sha256":sha(raw)},raw


def run(input_dir, output):
    os.umask(0o077)
    path=input_dir/"private-receipt.json"
    assert sha(path.read_bytes())==OLD_RECEIPT
    previous=json.loads(path.read_bytes())
    good=[x for x in previous if "sha256" in x]
    missing=[x for x in previous if "error" in x]
    assert len(good)==192 and len(missing)==96
    assert all(r["kind"]=="mods" and r["error"]=="AssertionError" for r in missing)
    output.mkdir(mode=0o700)
    total=0
    for r in good:
        old=input_dir/r["edition"]/(r["kind"]+".xml")
        dest=output/r["edition"]/(r["kind"]+".xml")
        assert sha(old.read_bytes())==r["sha256"]
        dest.parent.mkdir(exist_ok=True)
        os.link(old,dest)
        total+=r["bytes"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        recovered=pool.map(recover,(m["edition"] for m in missing))
        for receipt,raw in recovered:
            total+=len(raw)
            assert total<=MAX
            p=output/receipt["edition"]/"mods.xml"
            p.write_bytes(raw)
            good.append(receipt)
    (output/"private-receipt.json").write_text(json.dumps(good,sort_keys=True,indent=2)+"\n")
    print({"reused_files":192,"recovered_mods":96,"unique_admitted_bytes":total,
           "final_private_receipt_sha256":sha((output/"private-receipt.json").read_bytes())},flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--initial",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    args=a.parse_args()
    run(args.initial,args.output)
